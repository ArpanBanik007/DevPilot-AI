import { Shell } from '@/components/shell';
import { ChatWorkspace } from '@/components/chat-workspace';

export default function ChatPage() {
  return (
    <Shell
      title="Code chat"
      subtitle="Ask questions about your repositories and get answers grounded in your code."
    >
      <ChatWorkspace />
    </Shell>
  );
}
