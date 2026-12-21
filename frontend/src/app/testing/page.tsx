import { Shell } from '@/components/shell';
import { FlaskConical } from 'lucide-react';

export default function Testing() {
  return <Shell title="Test generator" subtitle="Generate unit tests for your connected repositories.">
    <section className="rounded-2xl border border-line bg-white p-8 text-center shadow-card">
      <span className="mx-auto grid h-11 w-11 place-items-center rounded-xl bg-emerald-50 text-emerald-600"><FlaskConical size={20}/></span>
      <h2 className="mt-4 text-sm font-bold">Test generation is not connected yet</h2>
      <p className="mx-auto mt-2 max-w-lg text-xs leading-5 text-muted">This workspace does not have a test generation API yet. Generated tests and recent runs will appear here after that feature is connected.</p>
    </section>
  </Shell>;
}
