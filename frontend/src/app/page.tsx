import { Shell } from '@/components/shell';
import { RepositoryManager } from '@/components/repository-manager';

export default function Dashboard() {
  return <Shell title="Overview" subtitle="Your connected GitHub repositories and their current stats.">
    <RepositoryManager compact />
  </Shell>;
}
