import React, { useState, useRef } from 'react';
import axios from 'axios';
import { Upload, Activity, AlertTriangle, CheckCircle, Image as ImageIcon, Loader2 } from 'lucide-react';

function App() {
  const [selectedFile, setSelectedFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState(null);
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);
  
  const fileInputRef = useRef(null);

  const handleFileChange = (e) => {
    const file = e.target.files[0];
    if (file) {
      setSelectedFile(file);
      setPreviewUrl(URL.createObjectURL(file));
      setResult(null);
      setError(null);
    }
  };

  const handleDragOver = (e) => {
    e.preventDefault();
  };

  const handleDrop = (e) => {
    e.preventDefault();
    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      const file = e.dataTransfer.files[0];
      setSelectedFile(file);
      setPreviewUrl(URL.createObjectURL(file));
      setResult(null);
      setError(null);
    }
  };

  const handlePredict = async () => {
    if (!selectedFile) return;

    setLoading(true);
    setError(null);
    
    const formData = new FormData();
    formData.append("file", selectedFile);

    try {
      const response = await axios.post("http://127.0.0.1:8000/predict", formData, {
        headers: { "Content-Type": "multipart/form-data" }
      });
      setResult(response.data);
    } catch (err) {
      console.error(err);
      setError("Failed to get prediction. Ensure backend is running.");
    } finally {
      setLoading(false);
    }
  };

  const getPriorityColor = (priority) => {
    if (priority === "High Priority") return "text-red-500";
    if (priority === "Medium Priority") return "text-yellow-500";
    return "text-green-500";
  };

  const getPriorityBg = (priority) => {
    if (priority === "High Priority") return "bg-red-500/20 border-red-500/50";
    if (priority === "Medium Priority") return "bg-yellow-500/20 border-yellow-500/50";
    return "bg-green-500/20 border-green-500/50";
  };

  const getPriorityIcon = (priority) => {
    if (priority === "High Priority") return <AlertTriangle className="w-6 h-6 text-red-500" />;
    if (priority === "Medium Priority") return <AlertTriangle className="w-6 h-6 text-yellow-500" />;
    return <CheckCircle className="w-6 h-6 text-green-500" />;
  };

  return (
    <div className="min-h-screen p-6 md:p-12 font-sans selection:bg-cyan-500/30">
      <div className="max-w-6xl mx-auto space-y-8">
        
        {/* Header */}
        <header className="flex items-center gap-4 border-b border-slate-800 pb-6">
          <div className="bg-cyan-500/20 p-3 rounded-xl">
            <Activity className="w-8 h-8 text-cyan-400" />
          </div>
          <div>
            <h1 className="text-3xl font-bold bg-clip-text text-transparent bg-gradient-to-r from-cyan-400 to-blue-500">
              AI Radiology Assistant
            </h1>
            <p className="text-slate-400 mt-1">Advanced Pneumonia Detection via Deep Learning & Grad-CAM</p>
          </div>
        </header>

        <div className="grid grid-cols-1 lg:grid-cols-2 gap-8">
          
          {/* Upload Section */}
          <section className="glass-panel p-6 flex flex-col gap-6">
            <h2 className="text-xl font-semibold flex items-center gap-2">
              <Upload className="w-5 h-5 text-cyan-400" />
              Upload X-Ray Scan
            </h2>
            
            <div 
              className={`border-2 border-dashed rounded-2xl p-8 text-center transition-all duration-200 flex flex-col items-center justify-center min-h-[300px] cursor-pointer
                ${previewUrl ? 'border-slate-700 bg-slate-800/30' : 'border-slate-600 hover:border-cyan-500/50 hover:bg-slate-800/50'}`}
              onClick={() => !previewUrl && fileInputRef.current?.click()}
              onDragOver={handleDragOver}
              onDrop={handleDrop}
            >
              {previewUrl ? (
                <div className="relative w-full h-full flex flex-col items-center group">
                  <img src={previewUrl} alt="X-ray preview" className="max-h-[400px] rounded-lg shadow-2xl object-contain" />
                  <div className="absolute inset-0 bg-black/60 opacity-0 group-hover:opacity-100 flex items-center justify-center transition-opacity rounded-lg">
                    <button 
                      onClick={(e) => {
                        e.stopPropagation();
                        setPreviewUrl(null);
                        setSelectedFile(null);
                        setResult(null);
                      }}
                      className="px-4 py-2 bg-red-500/80 hover:bg-red-500 text-white rounded-lg backdrop-blur-sm transition-colors"
                    >
                      Remove Image
                    </button>
                  </div>
                </div>
              ) : (
                <>
                  <div className="bg-slate-800 p-4 rounded-full mb-4">
                    <ImageIcon className="w-8 h-8 text-slate-400" />
                  </div>
                  <p className="text-slate-300 font-medium mb-2">Drag & drop your X-ray here</p>
                  <p className="text-slate-500 text-sm mb-6">Supports JPG, PNG (Max 5MB)</p>
                  <button 
                    className="px-6 py-2.5 bg-slate-800 hover:bg-slate-700 text-slate-200 rounded-lg transition-colors border border-slate-700 shadow-sm"
                    onClick={(e) => {
                      e.stopPropagation();
                      fileInputRef.current?.click();
                    }}
                  >
                    Browse Files
                  </button>
                </>
              )}
              <input 
                type="file" 
                ref={fileInputRef} 
                className="hidden" 
                accept="image/*"
                onChange={handleFileChange}
              />
            </div>

            <button
              onClick={handlePredict}
              disabled={!selectedFile || loading}
              className={`w-full py-4 rounded-xl font-semibold text-lg flex items-center justify-center gap-2 transition-all shadow-lg
                ${!selectedFile || loading 
                  ? 'bg-slate-800 text-slate-500 cursor-not-allowed' 
                  : 'bg-gradient-to-r from-cyan-500 to-blue-600 hover:from-cyan-400 hover:to-blue-500 text-white hover:shadow-cyan-500/25'}`}
            >
              {loading ? (
                <>
                  <Loader2 className="w-5 h-5 animate-spin" />
                  Analyzing X-ray...
                </>
              ) : (
                'Run AI Analysis'
              )}
            </button>
            {error && <p className="text-red-400 text-center text-sm">{error}</p>}
          </section>

          {/* Results Section */}
          <section className="flex flex-col gap-6">
            {!result && !loading && (
              <div className="glass-panel p-6 h-full flex flex-col items-center justify-center text-slate-500 text-center space-y-4">
                <Activity className="w-16 h-16 opacity-20" />
                <p>Upload an X-ray and run analysis to view AI predictions and Grad-CAM heatmaps.</p>
              </div>
            )}

            {loading && (
              <div className="glass-panel p-6 h-full flex flex-col items-center justify-center text-cyan-400 space-y-6">
                <div className="relative">
                  <div className="w-20 h-20 border-4 border-cyan-500/20 rounded-full"></div>
                  <div className="w-20 h-20 border-4 border-cyan-400 border-t-transparent rounded-full animate-spin absolute inset-0"></div>
                </div>
                <div className="text-center space-y-2">
                  <h3 className="text-xl font-semibold text-slate-200">Processing Scan</h3>
                  <p className="text-slate-400">Running deep learning models...</p>
                </div>
              </div>
            )}

            {result && !loading && (
              <div className="space-y-6 animate-in fade-in slide-in-from-bottom-4 duration-500">
                
                {/* Result Card */}
                <div className="glass-panel p-6 space-y-6">
                  <div className="flex items-start justify-between">
                    <div>
                      <h3 className="text-sm text-slate-400 uppercase tracking-wider font-semibold mb-1">AI Prediction</h3>
                      <div className="text-3xl font-bold text-white flex items-center gap-3">
                        {result.prediction}
                      </div>
                    </div>
                    <div className={`px-4 py-2 rounded-lg border flex items-center gap-2 ${getPriorityBg(result.priority)}`}>
                      {getPriorityIcon(result.priority)}
                      <span className={`font-semibold ${getPriorityColor(result.priority)}`}>
                        {result.priority}
                      </span>
                    </div>
                  </div>

                  <div className="space-y-2">
                    <div className="flex justify-between text-sm">
                      <span className="text-slate-400">Confidence Score</span>
                      <span className="font-mono font-semibold text-cyan-400">
                        {(result.confidence * 100).toFixed(1)}%
                      </span>
                    </div>
                    <div className="h-3 bg-slate-800 rounded-full overflow-hidden">
                      <div 
                        className="h-full bg-gradient-to-r from-cyan-400 to-blue-500 rounded-full transition-all duration-1000 ease-out"
                        style={{ width: `${result.confidence * 100}%` }}
                      ></div>
                    </div>
                  </div>
                </div>

                {/* Explanation Card */}
                <div className="glass-panel p-6 space-y-4">
                  <h3 className="text-lg font-semibold flex items-center gap-2">
                    <Activity className="w-5 h-5 text-purple-400" />
                    Clinical AI Analysis
                  </h3>
                  <div className="bg-slate-800/50 p-4 rounded-lg border border-slate-700">
                    <p className="text-slate-300 font-medium">{result.explanation}</p>
                  </div>
                  
                  <div className="grid grid-cols-1 md:grid-cols-2 gap-4 pt-2">
                    <div className="space-y-2">
                      <span className="text-xs text-slate-400 uppercase font-semibold">Original Scan</span>
                      <div className="rounded-xl overflow-hidden border border-slate-700 bg-black flex items-center justify-center min-h-[250px] relative">
                        <img 
                          src={result.original_image} 
                          alt="Original X-ray" 
                          className="w-full object-contain max-h-[300px]"
                        />
                      </div>
                    </div>
                    
                    <div className="space-y-2">
                      <span className="text-xs text-slate-400 uppercase font-semibold">Grad-CAM Attention Map</span>
                      <div className="rounded-xl overflow-hidden border border-slate-700 bg-black flex items-center justify-center min-h-[250px] relative">
                        <img 
                          src={result.heatmap} 
                          alt="Grad-CAM Heatmap" 
                          className="w-full object-contain max-h-[300px]"
                        />
                      </div>
                    </div>
                  </div>
                  
                  <p className="text-xs text-slate-500 leading-relaxed mt-4">
                    The highlighted regions on the right indicate where the neural network focused its attention. Bounding boxes highlight the most suspicious areas. This is an AI-assisted priority suggestion and not a definitive diagnostic mask.
                  </p>
                </div>

              </div>
            )}
          </section>

        </div>
      </div>
    </div>
  );
}

export default App;
