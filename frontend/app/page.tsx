"use client";

import { useState, useRef, useEffect } from "react";
import { motion, AnimatePresence } from "framer-motion";
import { Upload, X, File as FileIcon, Zap, CheckCircle, Activity, ChevronRight, AlertCircle, ScanLine } from "lucide-react";
import clsx from "clsx";

export default function Home() {
  const [file, setFile] = useState<File | null>(null);
  const [filePreview, setFilePreview] = useState<string | null>(null);
  const [overlay, setOverlay] = useState<string | null>(null);
  const [preds, setPreds] = useState<any[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [dragActive, setDragActive] = useState(false);
  const fileInputRef = useRef<HTMLInputElement>(null);

  // -- Handlers --

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const selected = e.target.files?.[0];
    if (selected) processFile(selected);
  };

  const processFile = (selected: File) => {
    setFile(selected);
    setFilePreview(URL.createObjectURL(selected));
    setOverlay(null);
    setPreds([]);
    setError(null);
  };

  const handleDrag = (e: React.DragEvent) => {
    e.preventDefault();
    e.stopPropagation();
    if (e.type === "dragenter" || e.type === "dragover") {
      setDragActive(true);
    } else if (e.type === "dragleave") {
      setDragActive(false);
    }
  };

  const handleDrop = (e: React.DragEvent) => {
    e.preventDefault();
    e.stopPropagation();
    setDragActive(false);
    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      processFile(e.dataTransfer.files[0]);
    }
  };

  async function handleUpload() {
    if (!file) return;
    setLoading(true);
    setError(null);

    const fd = new FormData();
    fd.append("file", file);

    try {
      // Simulate delay for dramatic effect if it's too fast? No, real speed is better.
      const res = await fetch("http://localhost:8000/predict", {
        method: "POST",
        body: fd,
      });

      if (!res.ok) throw new Error(`Server error: ${res.statusText}`);

      const data = await res.json();
      if (data.overlay_png_base64) {
        setOverlay(`data:image/png;base64,${data.overlay_png_base64}`);
        setPreds(data.predictions || []);
      } else {
        throw new Error("Invalid response format");
      }
    } catch (err: any) {
      console.error(err);
      setError(err.message || "Failed to connect to the backend.");
    } finally {
      setLoading(false);
    }
  }

  // Clear everything
  const reset = () => {
    setFile(null);
    setFilePreview(null);
    setOverlay(null);
    setPreds([]);
    setError(null);
  };

  // -- Render --

  return (
    <div className="min-h-screen relative overflow-hidden bg-[var(--background)] text-white font-sans selection:bg-[var(--primary)] selection:text-black">

      {/* Background Effects */}
      <div className="grid-bg" />
      <div className="absolute top-0 left-0 w-full h-[500px] bg-gradient-to-b from-[var(--primary)]/10 to-transparent pointer-events-none" />
      <div className="absolute bottom-0 right-0 w-[500px] h-[500px] bg-blue-600/10 blur-[100px] rounded-full pointer-events-none" />

      {/* Header */}
      <nav className="relative z-50 w-full glass border-b border-white/5 px-8 h-20 flex items-center justify-between">
        <div className="max-w-7xl mx-auto w-full flex justify-between items-center">
          <div className="flex items-center gap-3">
            <div className="w-8 h-8 rounded bg-gradient-to-tr from-cyan-400 to-blue-600 flex items-center justify-center shadow-[0_0_15px_rgba(0,240,255,0.3)]">
              <Activity className="text-white w-5 h-5" />
            </div>
            <span className="text-xl font-bold tracking-tight">XCA <span className="font-light text-white/50">Analysis</span></span>
          </div>
          <div className="hidden md:flex items-center gap-6 text-sm font-medium text-white/60">
            <span className="hover:text-white cursor-pointer transition-colors">Kaggle</span>
            <span className="hover:text-white cursor-pointer transition-colors">Github</span>
            <div className="w-px h-4 bg-white/10" />
            <div className="flex items-center gap-2 text-cyan-400">
              <span className="relative flex h-2 w-2">
                <span className="animate-ping absolute inline-flex h-full w-full rounded-full bg-cyan-400 opacity-75"></span>
                <span className="relative inline-flex rounded-full h-2 w-2 bg-cyan-500"></span>
              </span>
              Model Loaded
            </div>
          </div>
        </div>
      </nav>

      <main className="relative z-10 max-w-7xl mx-auto px-6 py-12 flex flex-col items-center">

        {/* Hero Section (Landing) */}
        <AnimatePresence mode="wait">
          {!filePreview && !overlay ? (
            <motion.div
              key="hero"
              initial={{ opacity: 0, y: 30 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: -30 }}
              className="w-full flex-1 flex flex-col items-center justify-center text-center relative z-10"
            >

              <div className="space-y-8 max-w-4xl mx-auto flex flex-col items-center">
                <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full bg-cyan-950/30 border border-cyan-500/30 text-xs font-mono text-cyan-300 backdrop-blur-md">
                  <Zap className="w-3 h-3" />
                  <span className="tracking-wider">YOLOv8 SEGMENTATION ENGINE</span>
                </div>

                <div className="space-y-6">
                  <h1 className="text-6xl md:text-8xl font-bold tracking-tight bg-clip-text text-transparent bg-gradient-to-b from-white via-white to-white/40 leading-[1.1]">
                    Coronary <br />
                    <span className="bg-gradient-to-r from-cyan-400 to-blue-500 bg-clip-text text-transparent">Intelligence</span>
                  </h1>
                  <p className="text-xl text-white/50 max-w-2xl mx-auto leading-relaxed">
                    Next-generation angiogram analysis. Instant vessel segmentation and identification powered by advanced computer vision.
                  </p>
                </div>

                {/* Upload Button Component */}
                <div
                  onClick={() => fileInputRef.current?.click()}
                  className="group relative cursor-pointer inline-flex"
                >
                  <input ref={fileInputRef} type="file" accept="image/*" className="hidden" onChange={handleFileChange} />

                  <div className="relative z-10 flex items-center gap-6 bg-white text-black pl-5 pr-8 py-4 rounded-full hover:scale-105 transition-transform duration-300 shadow-[0_0_50px_rgba(34,211,238,0.5)]">
                    <div className="w-14 h-14 bg-black rounded-full flex items-center justify-center text-white">
                      <Upload className="w-6 h-6" />
                    </div>
                    <div className="flex flex-col text-left">
                      <span className="text-base font-bold tracking-wide uppercase">Upload Angiogram</span>
                      <span className="text-[10px] opacity-60 font-mono tracking-wider">SUPPORTED: PNG, JPG</span>
                    </div>
                  </div>
                </div>


              </div>

            </motion.div>
          ) : !overlay ? (
            /* Selected File State */
            <motion.div
              key="preview"
              initial={{ opacity: 0, y: 20 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: -20 }}
              className="w-full max-w-md"
            >
              <div className="glass-card rounded-2xl p-6 relative overflow-hidden">
                <div className="flex items-start justify-between mb-6">
                  <div className="flex items-center gap-4">
                    <div className="w-12 h-12 rounded-lg bg-black/50 border border-white/10 overflow-hidden">
                      <img src={filePreview} className="w-full h-full object-cover opacity-80" />
                    </div>
                    <div>
                      <h3 className="font-medium text-white">{file?.name}</h3>
                      <p className="text-xs text-white/40 font-mono">{(file!.size / 1024 / 1024).toFixed(2)} MB • PNG</p>
                    </div>
                  </div>
                  <button onClick={reset} className="text-white/40 hover:text-white transition-colors">
                    <X className="w-5 h-5" />
                  </button>
                </div>

                {loading ? (
                  <div className="space-y-4 py-4">
                    <div className="relative h-2 w-full bg-white/5 rounded-full overflow-hidden">
                      <motion.div
                        className="absolute top-0 left-0 h-full bg-cyan-400 blur-[2px]"
                        initial={{ width: "0%" }}
                        animate={{ width: "100%" }}
                        transition={{ duration: 2, ease: "easeInOut" }}
                      />
                    </div>
                    <div className="flex items-center justify-between text-xs font-mono text-cyan-400">
                      <span className="flex items-center gap-2"><ScanLine className="w-3 h-3 animate-spin" /> SCANNING VESSELS...</span>
                      <span>PROCESSING</span>
                    </div>
                  </div>
                ) : (
                  <button
                    onClick={handleUpload}
                    className="w-full py-4 rounded-xl bg-gradient-to-r from-cyan-500 to-blue-600 text-white font-semibold shadow-lg shadow-cyan-500/20 hover:shadow-cyan-500/40 hover:scale-[1.02] active:scale-[0.98] transition-all duration-300"
                  >
                    Analyze Angiogram
                  </button>
                )}

                {error && (
                  <div className="mt-4 p-3 bg-red-500/10 border border-red-500/20 rounded-lg flex items-center gap-2 text-red-200 text-sm">
                    <AlertCircle className="w-4 h-4 text-red-400" />
                    {error}
                  </div>
                )}
              </div>
            </motion.div>
          ) : null}
        </AnimatePresence>

        {/* Results View */}
        <AnimatePresence>
          {overlay && (
            <motion.div
              initial={{ opacity: 0, y: 40 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ delay: 0.2 }}
              className="w-full flex flex-col gap-8"
            >
              <div className="flex items-center justify-between">
                <div className="flex items-center gap-4">
                  <button onClick={reset} className="glass px-4 py-2 rounded-lg text-sm text-white/60 hover:text-white hover:bg-white/5 transition-colors flex items-center gap-2">
                    <ChevronRight className="w-4 h-4 rotate-180" /> Back
                  </button>
                  <h2 className="text-2xl font-semibold">Analysis Results</h2>
                </div>
                <div className="flex items-center gap-2 px-4 py-2 rounded-full bg-green-500/10 border border-green-500/20 text-green-400 text-sm font-mono">
                  <CheckCircle className="w-4 h-4" />
                  Analysis Complete
                </div>
              </div>

              {/* Main Comparison Grid */}
              <div className="grid grid-cols-1 lg:grid-cols-2 gap-8">

                {/* Images Container */}
                <div className="flex flex-col gap-6">
                  {/* Original Image */}
                  <div className="glass-card p-1 rounded-2xl relative group">
                    <div className="absolute inset-0 bg-gradient-to-br from-white/5 to-transparent rounded-2xl pointer-events-none" />
                    <div className="relative bg-black/60 rounded-xl overflow-hidden aspect-[4/3] flex items-center justify-center">
                      <img src={filePreview!} className="w-full h-full object-contain" />
                      <div className="absolute top-4 left-4">
                        <span className="px-3 py-1 rounded-full bg-black/60 backdrop-blur text-xs font-mono text-white/80 border border-white/10">
                          ORIGINAL ACQUISITION
                        </span>
                      </div>
                    </div>
                  </div>

                  {/* AI Overlay Image */}
                  <div className="glass-card p-1 rounded-2xl relative group">
                    <div className="absolute inset-0 bg-gradient-to-br from-cyan-500/5 to-transparent rounded-2xl pointer-events-none" />
                    <div className="relative bg-black/60 rounded-xl overflow-hidden aspect-[4/3] flex items-center justify-center">
                      <img src={overlay} className="w-full h-full object-contain" />
                      <div className="absolute top-4 left-4">
                        <span className="px-3 py-1 rounded-full bg-black/60 backdrop-blur text-xs font-mono text-cyan-300 border border-cyan-500/30 shadow-[0_0_15px_rgba(34,211,238,0.2)]">
                          AI SEGMENTATION
                        </span>
                      </div>
                    </div>
                  </div>
                </div>

                {/* Stats & Details */}
                <div className="flex flex-col gap-6">
                  {/* Summary Stats */}
                  <div className="grid grid-cols-2 gap-4">
                    <div className="glass-card p-6 rounded-2xl">
                      <span className="text-white/40 text-sm font-medium uppercase tracking-wider">Detected Vessels</span>
                      <div className="text-4xl font-bold text-white mt-2">{preds.length}</div>
                    </div>
                    <div className="glass-card p-6 rounded-2xl flex flex-col justify-center">
                      <span className="text-white/40 text-sm font-medium uppercase tracking-wider">Model Confidence</span>
                      <div className="flex items-end gap-2 mt-2">
                        <span className="text-4xl font-bold text-cyan-400">
                          {preds.length > 0 ? (preds.reduce((acc, p) => acc + p.confidence, 0) / preds.length * 100).toFixed(0) : 0}%
                        </span>
                        <span className="text-sm text-white/40 mb-1">avg</span>
                      </div>
                    </div>
                  </div>

                  {/* Detailed List */}
                  <div className="flex-1 glass-card rounded-2xl p-6 overflow-hidden flex flex-col min-h-[600px]">
                    <h3 className="text-lg font-medium mb-4 flex items-center gap-2">
                      <Activity className="w-4 h-4 text-cyan-400" />
                      Vessel Breakdown
                    </h3>
                    <div className="overflow-y-auto pr-2 custom-scrollbar space-y-3 flex-1">
                      {preds.map((p, i) => (
                        <motion.div
                          key={i}
                          initial={{ opacity: 0, x: -20 }}
                          animate={{ opacity: 1, x: 0 }}
                          transition={{ delay: i * 0.1 }}
                          className="p-4 rounded-xl bg-white/5 border border-white/5 hover:bg-white/10 hover:border-white/10 transition-colors group"
                        >
                          <div className="flex items-start justify-between mb-3">
                            <div className="flex items-center gap-3">
                              <div className="w-3 h-3 rounded-full shadow-[0_0_8px_currentColor]" style={{ backgroundColor: p.color, color: p.color }} />
                              <div>
                                <div className="font-semibold text-white group-hover:text-cyan-200 transition-colors">{p.name}</div>
                                <div className="text-xs font-mono text-white/40">ARCADE ID: {p.arcade_id}</div>
                              </div>
                            </div>
                            <span className="text-xs font-mono text-cyan-400 bg-cyan-950/30 px-2 py-1 rounded border border-cyan-900/50">
                              {(p.confidence * 100).toFixed(1)}% CONF
                            </span>
                          </div>

                          <div className="space-y-3 pl-6 border-l border-white/5 ml-1.5">
                            <div className="text-sm text-white/70 leading-relaxed">
                              <span className="text-xs text-white/30 uppercase tracking-widest block mb-1">Description</span>
                              {p.description}
                            </div>

                            {p.significance && p.significance !== "-" && (
                              <div className="text-sm text-amber-100/80 leading-relaxed bg-amber-500/5 p-2 rounded border border-amber-500/10">
                                <span className="text-xs text-amber-500/50 uppercase tracking-widest block mb-1">Significance</span>
                                {p.significance}
                              </div>
                            )}
                          </div>
                        </motion.div>
                      ))}
                    </div>
                  </div>
                </div>

              </div>
            </motion.div>
          )}
        </AnimatePresence>

      </main>
    </div>
  );
}
