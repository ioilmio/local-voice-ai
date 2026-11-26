'use client';

import { XIcon } from '@phosphor-icons/react/dist/ssr';
import { Button } from '@/components/livekit/button';
import { cn } from '@/lib/utils';

export type CoachFeedbackState =
  | { phase: 'idle' }
  | { phase: 'generating' }
  | { phase: 'done'; feedback: string }
  | { phase: 'error'; message: string };

interface CoachFeedbackCardProps {
  state: CoachFeedbackState;
  onClose: () => void;
  className?: string;
}

export function CoachFeedbackCard({ state, onClose, className }: CoachFeedbackCardProps) {
  if (state.phase === 'idle') {
    return null;
  }

  return (
    <div
      role="dialog"
      aria-label="Feedback del coach"
      className={cn(
        'border-input/50 bg-background fixed right-4 bottom-28 z-50 flex max-h-[60vh] w-96 max-w-[calc(100vw-2rem)] flex-col rounded-xl border p-4 shadow-lg md:right-12',
        className
      )}
    >
      <div className="mb-2 flex items-center justify-between gap-2">
        <h2 className="text-sm font-semibold">Feedback del coach</h2>
        <Button
          variant="ghost"
          size="icon"
          aria-label="Chiudi feedback"
          onClick={onClose}
          className="h-7 w-7"
        >
          <XIcon weight="bold" />
        </Button>
      </div>

      {state.phase === 'generating' && (
        <p className="text-muted-foreground animate-pulse text-sm">
          Il coach sta analizzando la chiamata…
        </p>
      )}

      {state.phase === 'error' && <p className="text-destructive text-sm">{state.message}</p>}

      {state.phase === 'done' && (
        <div className="overflow-y-auto text-sm whitespace-pre-wrap">{state.feedback}</div>
      )}
    </div>
  );
}
