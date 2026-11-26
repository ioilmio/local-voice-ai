'use client';

import React, { useCallback, useEffect, useRef, useState } from 'react';
import { type RemoteParticipant, RoomEvent } from 'livekit-client';
import { motion } from 'motion/react';
import {
  useMaybeRoomContext,
  useSessionContext,
  useSessionMessages,
} from '@livekit/components-react';
import type { AppConfig } from '@/app-config';
import { ChatTranscript } from '@/components/app/chat-transcript';
import { CoachFeedbackCard, type CoachFeedbackState } from '@/components/app/coach-feedback-card';
import { PreConnectMessage } from '@/components/app/preconnect-message';
import { TileLayout } from '@/components/app/tile-layout';
import {
  AgentControlBar,
  type ControlBarControls,
} from '@/components/livekit/agent-control-bar/agent-control-bar';
import { cn } from '@/lib/utils';
import { ScrollArea } from '../livekit/scroll-area/scroll-area';

const MotionBottom = motion.create('div');

const BOTTOM_VIEW_MOTION_PROPS = {
  variants: {
    visible: {
      opacity: 1,
      translateY: '0%',
    },
    hidden: {
      opacity: 0,
      translateY: '100%',
    },
  },
  initial: 'hidden',
  animate: 'visible',
  exit: 'hidden',
  transition: {
    duration: 0.3,
    delay: 0.5,
    ease: 'easeOut',
  },
};

interface FadeProps {
  top?: boolean;
  bottom?: boolean;
  className?: string;
}

export function Fade({ top = false, bottom = false, className }: FadeProps) {
  return (
    <div
      className={cn(
        'from-background pointer-events-none h-4 bg-linear-to-b to-transparent',
        top && 'bg-linear-to-b',
        bottom && 'bg-linear-to-t',
        className
      )}
    />
  );
}

interface SessionViewProps {
  appConfig: AppConfig;
}

export const SessionView = ({
  appConfig,
  ...props
}: React.ComponentProps<'section'> & SessionViewProps) => {
  const session = useSessionContext();
  const { messages } = useSessionMessages(session);
  const room = useMaybeRoomContext();
  const [chatOpen, setChatOpen] = useState(false);
  const [coachState, setCoachState] = useState<CoachFeedbackState>({ phase: 'idle' });
  const scrollAreaRef = useRef<HTMLDivElement>(null);

  // Coach feedback arrives over the LiveKit data channel (topic
  // "coach-feedback") after the agent processes the "coach" request.
  useEffect(() => {
    if (!room) {
      return;
    }
    const onDataReceived = (
      data: Uint8Array,
      _participant?: RemoteParticipant,
      _kind?: unknown,
      topic?: string
    ) => {
      if (topic !== 'coach-feedback') {
        return;
      }
      try {
        const payload = JSON.parse(new TextDecoder().decode(data));
        if (payload?.type === 'coach_feedback' && typeof payload.feedback === 'string') {
          setCoachState({ phase: 'done', feedback: payload.feedback });
        } else if (payload?.type === 'coach_error') {
          setCoachState({
            phase: 'error',
            message: payload.message ?? 'Generazione del feedback fallita',
          });
        }
      } catch {
        // Malformed payload — ignore.
      }
    };
    room.on(RoomEvent.DataReceived, onDataReceived);
    return () => {
      room.off(RoomEvent.DataReceived, onDataReceived);
    };
  }, [room]);

  const handleEndSimulation = useCallback(() => {
    if (!room || coachState.phase === 'generating') {
      return;
    }
    setCoachState({ phase: 'generating' });
    void room.localParticipant
      .publishData(new TextEncoder().encode(JSON.stringify({ action: 'request_feedback' })), {
        reliable: true,
        topic: 'coach',
      })
      .catch(() => {
        setCoachState({ phase: 'error', message: 'Invio della richiesta fallito' });
      });
  }, [room, coachState.phase]);

  const closeCoachCard = useCallback(() => {
    setCoachState({ phase: 'idle' });
  }, []);

  const controls: ControlBarControls = {
    leave: true,
    microphone: true,
    chat: appConfig.supportsChatInput,
    camera: appConfig.supportsVideoInput,
    screenShare: appConfig.supportsVideoInput,
  };

  useEffect(() => {
    const lastMessage = messages.at(-1);
    const lastMessageIsLocal = lastMessage?.from?.isLocal === true;

    if (scrollAreaRef.current && lastMessageIsLocal) {
      scrollAreaRef.current.scrollTop = scrollAreaRef.current.scrollHeight;
    }
  }, [messages]);

  return (
    <section className="bg-background relative z-10 h-full w-full overflow-hidden" {...props}>
      {/* Chat Transcript */}
      <div
        className={cn(
          'fixed inset-0 grid grid-cols-1 grid-rows-1',
          !chatOpen && 'pointer-events-none'
        )}
      >
        <Fade top className="absolute inset-x-4 top-0 h-40" />
        <ScrollArea ref={scrollAreaRef} className="px-4 pt-40 pb-37.5 md:px-6 md:pb-50">
          <ChatTranscript
            hidden={!chatOpen}
            messages={messages}
            className="mx-auto max-w-2xl space-y-3 transition-opacity duration-300 ease-out"
          />
        </ScrollArea>
      </div>

      {/* Tile Layout */}
      <TileLayout chatOpen={chatOpen} />

      {/* Bottom */}
      <MotionBottom
        {...BOTTOM_VIEW_MOTION_PROPS}
        className="fixed inset-x-3 bottom-0 z-50 md:inset-x-12"
      >
        {appConfig.isPreConnectBufferEnabled && (
          <PreConnectMessage messages={messages} className="pb-4" />
        )}
        <div className="bg-background relative mx-auto max-w-2xl pb-3 md:pb-12">
          <Fade bottom className="absolute inset-x-0 top-0 h-4 -translate-y-full" />
          <AgentControlBar
            controls={controls}
            isConnected={session.isConnected}
            onDisconnect={session.end}
            onChatOpenChange={setChatOpen}
            onEndSimulation={appConfig.supportsCoachFeedback ? handleEndSimulation : undefined}
            endSimulationPending={coachState.phase === 'generating'}
          />
        </div>
      </MotionBottom>

      {appConfig.supportsCoachFeedback && (
        <CoachFeedbackCard state={coachState} onClose={closeCoachCard} />
      )}
    </section>
  );
};
