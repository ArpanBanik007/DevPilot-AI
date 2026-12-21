import { Shell } from '@/components/shell';
import { RepositoryManager } from '@/components/repository-manager';

export default function Repositories() {
  return <Shell title="Repositories" subtitle="Connect and manage the codebases DevPilot understands.">
    <RepositoryManager />
  </Shell>;
}
