import { Shell } from '@/components/shell';
import { RepositoryManager } from '@/components/repository-manager';

export default function Analytics() {
  return <Shell title="Analytics" subtitle="Live totals from repositories connected to your workspace.">
    <RepositoryManager compact />
  </Shell>;
}
