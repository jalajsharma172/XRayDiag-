import numpy as np
import cv2
import tensorflow as tf

def get_last_conv_layer(model):
    for layer in reversed(model.layers):
        # Using isinstance check to avoid AttributeError in newer TF versions
        if isinstance(layer, tf.keras.layers.Conv2D):
            return layer.name
    return None

def generate_gradcam(model, img_array, original_img, output_path):
    # Check if the model has a nested model (like MobileNetV2)
    inner_model = None
    for layer in model.layers:
        if isinstance(layer, tf.keras.models.Model):
            inner_model = layer
            break

    target_model = inner_model if inner_model else model
    last_conv_layer_name = get_last_conv_layer(target_model)
    
    if not last_conv_layer_name:
        # Fallback if no conv layer found
        cv2.imwrite(output_path, cv2.cvtColor(np.array(original_img), cv2.COLOR_RGB2BGR))
        return

    grad_model = tf.keras.models.Model(
        [target_model.inputs], [target_model.get_layer(last_conv_layer_name).output, target_model.output]
    )

    with tf.GradientTape() as tape:
        if inner_model:
            # We need to map the input through the layers before inner_model if there are any
            # Assuming input -> inner_model -> dense for simple transfer learning
            # Wait, inner_model IS the mobilenet layer.
            # Let's pass the input to the grad model
            last_conv_layer_output, preds = grad_model(img_array)
            # The predictions here are from the inner_model. 
            # We need the gradient of the FINAL class prediction with respect to the conv layer.
            # So we should use the full model to get the class channel.
            # Actually it's easier to use the full model if possible.
            pass

    # A safer, more general approach for Grad-CAM with nested models:
    # Use GradientTape on the full model, but watch the inner conv layer.
    
    # We create a model that outputs the final prediction AND the intermediate conv layer.
    # We can do this by finding the conv layer. If it's inside a nested model, 
    # we can't easily construct a single Keras model that outputs both without flattening the model or using eager execution.
    
    # Let's use eager execution with tape.watch()
    # But inner layers don't expose their outputs directly unless we create a sub-model.
    
    # For simplicity, if there is an inner model, we assume transfer learning where:
    # model = Sequential([inner_model, Flatten, Dense])
    
    # Let's construct a general Grad-CAM that works for this.
    try:
        if inner_model:
            # Create a model that outputs inner_model's final conv layer
            inner_grad_model = tf.keras.models.Model(
                [inner_model.inputs], 
                [inner_model.get_layer(last_conv_layer_name).output, inner_model.output]
            )
            
            with tf.GradientTape() as tape:
                conv_outputs, inner_preds = inner_grad_model(img_array)
                tape.watch(conv_outputs)
                # Pass through the rest of the main model
                x = inner_preds
                # Find layers after inner_model
                inner_idx = model.layers.index(inner_model)
                for layer in model.layers[inner_idx+1:]:
                    x = layer(x)
                preds = x
                pred_index = tf.argmax(preds[0])
                class_channel = preds[:, pred_index]
        else:
            grad_model = tf.keras.models.Model(
                [model.inputs], [model.get_layer(last_conv_layer_name).output, model.output]
            )
            with tf.GradientTape() as tape:
                conv_outputs, preds = grad_model(img_array)
                pred_index = tf.argmax(preds[0])
                class_channel = preds[:, pred_index]

        grads = tape.gradient(class_channel, conv_outputs)
        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

        conv_outputs = conv_outputs[0]
        heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
        heatmap = tf.squeeze(heatmap)
        heatmap = tf.maximum(heatmap, 0) / tf.math.reduce_max(heatmap)
        heatmap = heatmap.numpy()
        
    except Exception as e:
        print(f"Grad-CAM error: {e}")
        # Fallback to no heatmap if something goes wrong
        heatmap = np.zeros((original_img.size[1], original_img.size[0]))

    heatmap = np.uint8(255 * heatmap)
    
    original_cv = cv2.cvtColor(np.array(original_img), cv2.COLOR_RGB2BGR)
    
    # Resize heatmap to match original image size
    heatmap_resized = cv2.resize(heatmap, (original_cv.shape[1], original_cv.shape[0]))
    
    # PRIORITY 1: Adaptive Thresholding
    # Keep only the top 15% relative to THIS specific image's highest activation for DenseNet
    max_val = np.max(heatmap_resized)
    threshold_val = max_val * 0.85
    heatmap_resized[heatmap_resized < threshold_val] = 0
    
    # Apply colormap
    jet = cv2.applyColorMap(heatmap_resized, cv2.COLORMAP_JET)
    
    # Superimpose the heatmap using a mask where heatmap > 0
    mask = heatmap_resized > 0
    mask_3d = np.repeat(mask[:, :, np.newaxis], 3, axis=2)
    
    blended = cv2.addWeighted(original_cv, 0.6, jet, 0.4, 0)
    superimposed_img = np.where(mask_3d, blended, original_cv)
    
    # Convert heatmap to a strict binary image for contours
    core_threshold = int(max_val * 0.85)
    _, thresh = cv2.threshold(heatmap_resized, core_threshold, 255, cv2.THRESH_BINARY)
    
    # PRIORITY 2: Gaussian Blur before contour detection
    blurred_thresh = cv2.GaussianBlur(thresh, (9, 9), 0)
    
    # Morphological closing to group adjacent dense activations common in DenseNet
    kernel = np.ones((11,11), np.uint8)
    closed_thresh = cv2.morphologyEx(blurred_thresh, cv2.MORPH_CLOSE, kernel)
    
    # Find contours
    contours, _ = cv2.findContours(closed_thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # Sort contours by area descending
    contours = sorted(contours, key=cv2.contourArea, reverse=True)
    
    # PRIORITY 5: Limit boxes to top 1 largest region temporarily
    for cnt in contours[:1]:
        # PRIORITY 3: Contour area filtering
        # Ignore small regions (noise) that DenseNet might output as stray features
        if cv2.contourArea(cnt) > 1000:
            x, y, w, h = cv2.boundingRect(cnt)
            
            # PRIORITY 4: Bounding Box Padding
            padding = 10
            x_pad = max(0, x - padding)
            y_pad = max(0, y - padding)
            w_pad = min(original_cv.shape[1] - x_pad, w + 2*padding)
            h_pad = min(original_cv.shape[0] - y_pad, h + 2*padding)
            
            # Draw red bounding box
            cv2.rectangle(superimposed_img, (x_pad, y_pad), (x_pad+w_pad, y_pad+h_pad), (0, 0, 255), 2)
            # Add label
            cv2.putText(superimposed_img, "Suspicious Region", (x_pad, max(15, y_pad-10)), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2, cv2.LINE_AA)

    cv2.imwrite(output_path, superimposed_img)
