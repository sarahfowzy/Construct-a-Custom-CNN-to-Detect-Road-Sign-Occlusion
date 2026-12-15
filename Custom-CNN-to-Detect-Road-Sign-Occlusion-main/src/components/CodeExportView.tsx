import React, { useMemo, useState } from 'react';
import { Copy, Check, Download } from 'lucide-react';
import type { ModelConfig } from '../types/perception';
import { generatePyTorchCode, generateTensorFlowCode } from '../engine/codeExporter';

interface CodeExportViewProps {
  config: ModelConfig;
}

export const CodeExportView: React.FC<CodeExportViewProps> = ({ config }) => {
  const [framework, setFramework] = useState<'pytorch' | 'tensorflow'>('pytorch');
  const [copied, setCopied] = useState(false);

  const code = useMemo(() => {
    return framework === 'pytorch' ? generatePyTorchCode(config) : generateTensorFlowCode(config);
  }, [framework, config]);

  const filename =
    framework === 'pytorch' ? 'dual_head_sign_occlusion_pytorch.py' : 'dual_head_sign_occlusion_tf.py';

  const handleCopy = async () => {
    await navigator.clipboard.writeText(code);
    setCopied(true);
    setTimeout(() => setCopied(false), 1800);
  };

  const handleDownload = () => {
    const blob = new Blob([code], { type: 'text/x-python;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="bg-white border border-slate-200 rounded-lg overflow-hidden">
      <div className="px-5 py-4 border-b border-slate-200 flex flex-wrap items-center justify-between gap-4">
        <div>
          <h2 className="text-base font-semibold text-slate-900">
            05. Reproducible Python Reference Implementation
          </h2>
          <p className="text-xs text-slate-500 mt-0.5 font-mono">
            {filename} · Synced to {config.numConvBlocks} Conv Blocks · α={config.clsLossWeight.toFixed(2)} · β=
            {config.occLossWeight.toFixed(2)}
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-3">
          <div className="flex items-center gap-1 p-1 bg-slate-100 rounded-md">
            <button
              type="button"
              onClick={() => setFramework('pytorch')}
              className={`px-3 py-1 text-xs font-medium rounded transition-colors ${
                framework === 'pytorch'
                  ? 'bg-white text-slate-900 shadow-xs'
                  : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              PyTorch
            </button>
            <button
              type="button"
              onClick={() => setFramework('tensorflow')}
              className={`px-3 py-1 text-xs font-medium rounded transition-colors ${
                framework === 'tensorflow'
                  ? 'bg-white text-slate-900 shadow-xs'
                  : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              TensorFlow / Keras
            </button>
          </div>

          <button
            type="button"
            onClick={handleCopy}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-slate-700 bg-white border border-slate-200 hover:bg-slate-50 rounded-md"
          >
            {copied ? <Check className="w-3.5 h-3.5 text-emerald-600" /> : <Copy className="w-3.5 h-3.5" />}
            {copied ? 'Copied' : 'Copy'}
          </button>

          <button
            type="button"
            onClick={handleDownload}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-semibold text-white bg-slate-900 hover:bg-slate-800 rounded-md"
          >
            <Download className="w-3.5 h-3.5" />
            Download .py
          </button>
        </div>
      </div>

      <pre className="p-5 overflow-x-auto text-xs font-mono leading-relaxed text-slate-800 bg-slate-50 max-h-[640px]">
        <code>{code}</code>
      </pre>
    </div>
  );
};
