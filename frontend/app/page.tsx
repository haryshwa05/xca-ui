"use client";

import { useState, useRef } from "react";

export default function Home() {
  const [file, setFile] = useState<File | null>(null);
  const [filePreview, setFilePreview] = useState<string | null>(null);
  const [overlay, setOverlay] = useState<string | null>(null);
  const [preds, setPreds] = useState<any[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const selected = e.target.files?.[0];
    if (selected) {
      setFile(selected);
      setFilePreview(URL.createObjectURL(selected));
      setOverlay(null);
      setPreds([]);
      setError(null);
    }
  };

  async function handleUpload() {
    if (!file) {
      setError("Please select an image first.");
      return;
    }
    setLoading(true);
    setError(null);

    const fd = new FormData();
    fd.append("file", file);

    try {
      const res = await fetch("http://localhost:8000/predict", {
        method: "POST",
        body: fd,
      });

      if (!res.ok) {
        throw new Error(`Server error: ${res.statusText}`);
      }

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

  const vesselCount = preds.length;

  return (
    <div className="min-h-screen bg-neutral-900 text-neutral-100 font-sans selection:bg-blue-500/30">

      {/* Header */}
      <nav className="w-full bg-neutral-950 border-b border-neutral-800 py-4 px-8">
        <div className="max-w-[1800px] mx-auto flex items-center justify-between">
          <h1 className="text-2xl font-bold tracking-tight text-white">XCA <span className="text-neutral-500 font-normal">Diagnostic Suite</span></h1>
          <div className="text-sm text-neutral-500 font-mono">v1.2.0-Enterprise</div>
        </div>
      </nav>

      <main className="max-w-[1800px] mx-auto px-6 py-8 flex flex-col items-center">

        {/* Upload & Action Bar */}
        <div className="w-full mb-12 flex flex-col items-center gap-6">
          <div className="text-center space-y-2">
            <h2 className="text-4xl font-light text-white">Coronary Vessel Segmentation</h2>
            <p className="text-neutral-400 max-w-2xl mx-auto">
              Automated angiogram analysis for rapid identification of coronary artery segments.
            </p>
          </div>

          <div className="w-full max-w-xl">
            {!filePreview ? (
              <div
                onClick={() => fileInputRef.current?.click()}
                className="cursor-pointer border-2 border-dashed border-neutral-700 hover:border-blue-500 hover:bg-neutral-800/50 rounded-lg p-12 text-center transition-all duration-200"
              >
                <input ref={fileInputRef} type="file" accept="image/*" className="hidden" onChange={handleFileChange} />
                <div className="flex flex-col items-center gap-3 text-neutral-400">
                  <svg className="w-12 h-12" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path strokeLinecap="round" strokeLinejoin="round" strokeWidth={1.5} d="M4 16v1a3 3 0 003 3h10a3 3 0 003-3v-1m-4-8l-4-4m0 0L8 8m4-4v12" /></svg>
                  <span className="text-lg font-medium">Click to upload Angiogram</span>
                </div>
              </div>
            ) : (
              <div className="flex items-center gap-4 bg-neutral-800 p-2 rounded-lg border border-neutral-700">
                <div className="h-16 w-16 bg-black rounded overflow-hidden shrink-0">
                  <img src={filePreview} className="w-full h-full object-cover" />
                </div>
                <div className="flex-1 min-w-0">
                  <p className="truncate text-white font-medium">{file?.name}</p>
                  <button onClick={() => { setFile(null); setFilePreview(null); setOverlay(null); }} className="text-xs text-red-400 hover:text-red-300">Remove</button>
                </div>
                <button
                  onClick={handleUpload}
                  disabled={loading}
                  className="px-6 py-3 bg-blue-600 hover:bg-blue-500 text-white rounded-md font-semibold disabled:opacity-50 disabled:cursor-not-allowed transition-colors"
                >
                  {loading ? "Processing..." : "Run Analysis"}
                </button>
              </div>
            )}

            {error && <div className="mt-4 p-3 bg-red-900/20 border border-red-900/50 text-red-200 rounded text-center">{error}</div>}
          </div>
        </div>

        {/* Results Section */}
        {overlay && (
          <div className="w-full flex flex-col gap-12 animate-in fade-in duration-700">

            {/* 1. Imagery */}
            <div className="grid grid-cols-1 lg:grid-cols-2 gap-6 w-full">
              {/* Original */}
              <div className="bg-neutral-800 rounded-xl overflow-hidden border border-neutral-700 shadow-xl">
                <div className="bg-neutral-900 px-4 py-3 border-b border-neutral-700 flex justify-between items-center">
                  <span className="font-semibold text-neutral-300">Original Acquisition</span>
                </div>
                <div className="relative aspect-square md:aspect-[4/3] bg-black">
                  <img src={filePreview!} className="w-full h-full object-contain" />
                </div>
              </div>

              {/* Overlay */}
              <div className="bg-neutral-800 rounded-xl overflow-hidden border border-neutral-700 shadow-xl">
                <div className="bg-neutral-900 px-4 py-3 border-b border-neutral-700 flex justify-between items-center">
                  <span className="font-semibold text-blue-200">AI Segmentation Overlay</span>
                  <span className="text-xs text-neutral-500 font-mono">Model: YOLOv8-Seg</span>
                </div>
                <div className="relative aspect-square md:aspect-[4/3] bg-black">
                  <img src={overlay} className="w-full h-full object-contain" />
                </div>
              </div>
            </div>

            {/* 2. Data Grid (Full Width, Big Cards) */}
            <div className="w-full">
              <div className="flex items-baseline justify-between mb-6 border-b border-neutral-800 pb-4">
                <h3 className="text-2xl font-light text-white">Detected Anatomy</h3>
                <div className="flex items-center gap-2">
                  <span className="text-4xl font-bold text-white">{vesselCount}</span>
                  <span className="text-sm text-neutral-500 uppercase tracking-wider">Segments ID'd</span>
                </div>
              </div>

              <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-3 gap-6">
                {preds.map((p, i) => (
                  <div
                    key={i}
                    className="bg-neutral-800 border border-neutral-700 rounded-xl p-6 flex flex-col gap-4 hover:border-neutral-500 transition-colors shadow-lg"
                  >
                    {/* Card Header */}
                    <div className="flex items-start justify-between">
                      <div className="flex items-center gap-4">
                        <div
                          className="w-6 h-6 rounded-full border-2 border-white/20 shadow-sm"
                          style={{ backgroundColor: p.color || "#666" }}
                        ></div>
                        <div>
                          <h4 className="text-xl font-bold text-white leading-tight">{p.name || p.syntax_name}</h4>
                          <div className="text-xs font-mono text-neutral-500 mt-1">ARCADE ID: {p.arcade_id}</div>
                        </div>
                      </div>
                      <div className="bg-neutral-900 border border-neutral-700 px-2 py-1 rounded text-neutral-300 font-mono text-sm">
                        {(p.confidence * 100).toFixed(1)}%
                      </div>
                    </div>

                    {/* Card Body */}
                    <div className="space-y-3 mt-2">
                      <div className="bg-neutral-900/50 p-3 rounded-lg border border-neutral-800">
                        <span className="block text-xs uppercase tracking-wider text-blue-400/80 font-bold mb-1">Description</span>
                        <p className="text-sm text-neutral-300 leading-relaxed">
                          {p.description}
                        </p>
                      </div>
                      <div className="bg-neutral-900/50 p-3 rounded-lg border border-neutral-800">
                        <span className="block text-xs uppercase tracking-wider text-amber-500/80 font-bold mb-1">Clinical Significance</span>
                        <p className="text-sm text-neutral-300 leading-relaxed">
                          {p.significance}
                        </p>
                      </div>
                    </div>
                  </div>
                ))}
              </div>
            </div>

          </div>
        )}

      </main>
    </div>
  );
}
