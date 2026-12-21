import { Shell } from '@/components/shell';
import { Bug } from 'lucide-react';

export default function Debugging() {
  return <Shell title="Debugging" subtitle="Analyze errors from your connected codebase.">
    <section className="rounded-2xl border border-line bg-white p-8 text-center shadow-card">
      <span className="mx-auto grid h-11 w-11 place-items-center rounded-xl bg-rose-50 text-rose-600"><Bug size={20}/></span>
      <h2 className="mt-4 text-sm font-bold">Debug analysis is not connected yet</h2>
      <p className="mx-auto mt-2 max-w-lg text-xs leading-5 text-muted">There is no debugging API or saved analysis data in this workspace yet. Analysis results will appear here after that feature is connected.</p>
    </section>
  </Shell>;
}
