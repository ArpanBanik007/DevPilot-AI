import { FileCode2, MapPin } from 'lucide-react';

export type SourceCitation = {
  file_path: string;
  start_line: number;
  end_line: number;
  symbol_name?: string | null;
};

export function SourceCitations({ citations }: { citations: SourceCitation[] }) {
  if (citations.length === 0) return null;

  return (
    <section aria-label="Source citations" className="mt-4 border-t border-line pt-3">
      <p className="mb-2 flex items-center gap-1.5 text-[11px] font-semibold text-muted">
        <MapPin size={13} aria-hidden="true" /> Sources
      </p>
      <ul className="flex flex-wrap gap-2">
        {citations.map((citation, index) => (
          <li
            key={`${citation.file_path}:${citation.start_line}-${citation.end_line}:${index}`}
            className="flex min-w-0 items-center gap-2 rounded-lg border border-violet/15 bg-violet/[0.045] px-2.5 py-2 text-xs"
          >
            <FileCode2 size={14} className="shrink-0 text-violet" aria-hidden="true" />
            <span className="min-w-0">
              {citation.symbol_name && (
                <span className="mr-2 font-medium text-ink">{citation.symbol_name}</span>
              )}
              <code className="break-all text-[11px] text-slate-600">{citation.file_path}</code>
            </span>
            <span className="shrink-0 rounded bg-white px-1.5 py-1 font-mono text-[10px] text-muted">
              L{citation.start_line}–L{citation.end_line}
            </span>
          </li>
        ))}
      </ul>
    </section>
  );
}
