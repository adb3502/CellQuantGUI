/**
 * The app's one assistant: the chat store and the apply flow wired to the
 * real client, router and session, plus the panel's open state. Components
 * take these as props (defaulting here), so tests can pass fakes.
 */

import { get, writable } from 'svelte/store';
import { goto } from '$app/navigation';
import { persisted } from '$lib/shell/persist';
import { sessionId } from '$stores/session';
import { applyProposal, cancelChat, deleteChat, reportOutcome, streamChat } from './client';
import { createChatStore, type SendContext } from './chat';
import { uiSnapshot } from './controls';
import { kbParams, screenForRoute } from './kb';
import type { ApplyDeps } from './apply';
import type { Feature } from './types';

export const assistantChat = createChatStore({ stream: streamChat, cancel: cancelChat, remove: deleteChat });

export const applyDeps: ApplyDeps = {
	navigate: (route) => goto(route),
	params: kbParams,
	sessionId: () => get(sessionId),
	applyProposal,
	reportOutcome
};

/** Whether the assistant panel is open (remembered per login). */
export const assistantOpen = persisted<boolean>('assistant.open', false, {
	scope: 'login',
	validate: (v): v is boolean => typeof v === 'boolean'
});

/**
 * The last `data-cq-control` the person focused outside the assistant (the shell keeps it
 * current): the focused control of a chat turn typed in the panel, and of "Explain this control".
 */
export const lastControl = writable<string | null>(null);

/** A question another part of the app asks the panel to send (Explain, Setup helper). */
export const pendingAsk = writable<{ message: string; feature: Feature } | null>(null);

/**
 * Where the person is and what is on screen, for one chat turn: the route and
 * its knowledge-base screen, the focused control (the nearest
 * `data-cq-control` anchor around the focused element), and the settings from
 * the registered controls. Ids the engine does not know are dropped there.
 */
export async function currentContext(): Promise<SendContext> {
	const route = typeof window !== 'undefined' ? window.location.pathname : '';
	let screen: string | null = null;
	let ui = {};
	try {
		screen = await screenForRoute(route);
		ui = uiSnapshot(await kbParams());
	} catch {
		// knowledge base unreachable: the turn still goes, without screen or settings
	}
	const anchor =
		typeof document !== 'undefined'
			? (document.activeElement?.closest?.('[data-cq-control]') as HTMLElement | null)
			: null;
	return {
		sessionId: get(sessionId),
		appState: { route, screen, focused_control: anchor?.dataset.cqControl ?? get(lastControl) },
		ui
	};
}

export function askAssistant(message: string, feature: Feature): void {
	pendingAsk.set({ message, feature });
	assistantOpen.set(true);
}

/** What the Set-up helper asks. */
export const SETUP_MESSAGE = 'Suggest how to set up this experiment.';
