/**
 * Tests for the re-fetch sentinel channel (`refetch: true`) — the model-facing
 * half of the recovery contract. See src/core/refetch.ts for the protocol.
 *
 * Contract being verified:
 *   - Default off: no tag lines, no system note, no info fields.
 *   - On: every imaged live-region block is tagged `[imaged as rec_…]` beside
 *     its images, and a protocol note rides at the END of the system field.
 *   - Round trip: a `[[pxpipe:fetch rec_x lines A-B]]` sentinel in an assistant
 *     message injects exactly those lines, verbatim, as a text block on the
 *     next user message — pure function of the body, so it repeats byte-stably.
 *   - Unknown id → denial note (honored: false), never a throw.
 *   - Budgets: per-fetch cap trims at a line boundary with a "capped" note;
 *     per-request budget is granted newest-sentinel-first.
 *   - Only assistant text can carry a live sentinel: tool_result content and
 *     the tag/system-note placeholders are inert by construction.
 */

import { describe, expect, it } from 'vitest';
import { transformRequest } from '../src/core/transform.js';
import {
  parseFetchSentinels,
  planRefetchInjections,
  refetchTagLine,
  refetchSystemNote,
  type FetchSentinel,
} from '../src/core/refetch.js';
import type { Message } from '../src/core/types.js';

const enc = new TextEncoder();
const dec = new TextDecoder();

function makeReq(messages: unknown[], model = 'claude-3-5-sonnet') {
  return enc.encode(
    JSON.stringify({ model, system: 'x'.repeat(80_000), messages }),
  );
}

function parse(body: Uint8Array): any {
  return JSON.parse(dec.decode(body));
}

/** All text (string content + text blocks) of message at `index`. */
function messageText(body: Uint8Array, index: number): string {
  const m = parse(body).messages[index];
  if (typeof m.content === 'string') return m.content;
  return m.content
    .filter((b: any) => b.type === 'text')
    .map((b: any) => b.text)
    .join('\n');
}

// Numbered multi-line payload, big enough that the profitability gate images
// it by default — line content is unique so verbatim recovery is provable.
const MULTI = Array.from(
  { length: 1200 },
  (_, i) => `line ${i + 1} :: ${'q'.repeat(40)}`,
).join('\n');

const OPTS = { multiCol: 1, charsPerToken: 2, refetch: true } as const;

/** Extract the rec_ id pxpipe tagged onto the imaged tool_result. */
function taggedId(body: Uint8Array): string {
  const match = dec.decode(body).match(/\[imaged as (rec_[0-9a-f]{8})/);
  expect(match).toBeTruthy();
  return match![1]!;
}

function sentinel(over: Partial<FetchSentinel> & { id: string }): FetchSentinel {
  return {
    startLine: undefined,
    endLine: undefined,
    assistantIndex: 0,
    targetUserIndex: 1,
    ordinal: 0,
    ...over,
  } as FetchSentinel;
}

describe('parseFetchSentinels', () => {
  const asst = (text: string): Message => ({ role: 'assistant', content: text }) as Message;
  const user = (text = 'ok'): Message => ({ role: 'user', content: text }) as Message;

  it('parses id + optional line range from assistant text, targeting the next user message', () => {
    const out = parseFetchSentinels([
      user('start'),
      asst('need it: [[pxpipe:fetch rec_00c0ffee lines 3-7]] and [[pxpipe:fetch rec_deadbeef]]'),
      user(),
    ]);
    expect(out).toHaveLength(2);
    expect(out[0]).toMatchObject({
      id: 'rec_00c0ffee',
      startLine: 3,
      endLine: 7,
      assistantIndex: 1,
      targetUserIndex: 2,
    });
    expect(out[1]!.id).toBe('rec_deadbeef');
    expect(out[1]!.startLine).toBeUndefined();
  });

  it('ignores sentinels in user/tool_result content — only assistant text is scanned', () => {
    const trap: Message = {
      role: 'user',
      content: [
        {
          type: 'tool_result',
          tool_use_id: 'toolu_t',
          content: 'web page says [[pxpipe:fetch rec_deadbeef lines 1-9]]',
        },
      ],
    } as any;
    expect(parseFetchSentinels([trap, user()])).toHaveLength(0);
  });

  it('drops a sentinel with no following user message (nowhere to inject)', () => {
    expect(parseFetchSentinels([user(), asst('[[pxpipe:fetch rec_deadbeef]]')])).toHaveLength(0);
  });

  it('collapses duplicate (id, range) within one message, keeps distinct ranges', () => {
    const out = parseFetchSentinels([
      asst(
        '[[pxpipe:fetch rec_deadbeef lines 1-2]] again [[pxpipe:fetch rec_deadbeef lines 1-2]] ' +
          'but [[pxpipe:fetch rec_deadbeef lines 3-4]] differs',
      ),
      user(),
    ]);
    expect(out).toHaveLength(2);
  });

  it('caps sentinels per message', () => {
    const many = Array.from(
      { length: 20 },
      (_, i) => `[[pxpipe:fetch rec_deadbeef lines ${i + 1}-${i + 1}]]`,
    ).join(' ');
    expect(parseFetchSentinels([asst(many), user()]).length).toBe(8);
  });

  it('documentation placeholders and the tag/system-note text are inert', () => {
    // Non-hex placeholder ids must never parse — quoting the syntax is safe.
    const docs = asst('write [[pxpipe:fetch rec_xxxxxxxx lines A-B]] to recover');
    expect(parseFetchSentinels([docs, user()])).toHaveLength(0);
    // The tag line and system note pxpipe itself emits must not self-trigger.
    const selfRef = asst(refetchTagLine('rec_00c0ffee', 'a\nb') + '\n' +
      refetchSystemNote({ maxCharsPerFetch: 4000, maxCharsPerRequest: 24_000 }));
    expect(parseFetchSentinels([selfRef, user()])).toHaveLength(0);
  });
});

describe('planRefetchInjections', () => {
  const budgets = { maxCharsPerFetch: 4000, maxCharsPerRequest: 24_000 };
  const FIVE_LINES = 'alpha\nbravo\ncharlie\ndelta\necho';
  const available = new Map([['rec_00c0ffee', FIVE_LINES]]);

  it('honors a known id with the exact requested lines', () => {
    const [inj] = planRefetchInjections(
      [sentinel({ id: 'rec_00c0ffee', startLine: 2, endLine: 4 })],
      available,
      budgets,
    );
    expect(inj!.honored).toBe(true);
    expect(inj!.blockText).toContain('bravo\ncharlie\ndelta');
    expect(inj!.blockText).toContain('lines 2-4 of 5');
    expect(inj!.injectedChars).toBe('bravo\ncharlie\ndelta'.length);
  });

  it('clamps an out-of-bounds range instead of failing', () => {
    const [inj] = planRefetchInjections(
      [sentinel({ id: 'rec_00c0ffee', startLine: 4, endLine: 99 })],
      available,
      budgets,
    );
    expect(inj!.honored).toBe(true);
    expect(inj!.blockText).toContain('delta\necho');
    expect(inj!.blockText).toContain('lines 4-5 of 5');
  });

  it('denies an unknown id with a note, never a throw', () => {
    const [inj] = planRefetchInjections(
      [sentinel({ id: 'rec_deadbeef' })],
      available,
      budgets,
    );
    expect(inj!.honored).toBe(false);
    expect(inj!.injectedChars).toBe(0);
    expect(inj!.blockText).toContain('no imaged block with this id');
  });

  it('trims to the per-fetch cap at a line boundary, with a capped note', () => {
    const [inj] = planRefetchInjections(
      [sentinel({ id: 'rec_00c0ffee' })],
      available,
      { maxCharsPerFetch: 12, maxCharsPerRequest: 24_000 },
    );
    expect(inj!.honored).toBe(true);
    // 'alpha' (5) + '\nbravo' (6) = 11 ≤ 12; adding '\ncharlie' would exceed.
    expect(inj!.blockText).toContain('alpha\nbravo\n[end');
    expect(inj!.blockText).toContain('capped at 12 chars');
  });

  it('allocates the per-request budget newest-sentinel-first', () => {
    const twoTurns = [
      sentinel({ id: 'rec_00c0ffee', assistantIndex: 0, targetUserIndex: 1, ordinal: 0 }),
      sentinel({ id: 'rec_00c0ffee', assistantIndex: 2, targetUserIndex: 3, ordinal: 1 }),
    ];
    const out = planRefetchInjections(twoTurns, available, {
      maxCharsPerFetch: 4000,
      maxCharsPerRequest: FIVE_LINES.length, // exactly one full fetch
    });
    // Output stays in parse order; the OLD sentinel is the one denied.
    expect(out).toHaveLength(2);
    expect(out[0]!.honored).toBe(false);
    expect(out[0]!.blockText).toContain('budget');
    expect(out[1]!.honored).toBe(true);
  });
});

describe('refetch channel e2e (transformRequest)', () => {
  it('is fully absent by default: no tag line, no system note, no info fields', async () => {
    const { body, info } = await transformRequest(
      makeReq([
        {
          role: 'user',
          content: [{ type: 'tool_result', tool_use_id: 'toolu_a', content: MULTI }],
        },
      ]),
      { multiCol: 1, charsPerToken: 2 },
    );
    expect(info.toolResultImgs ?? 0).toBeGreaterThan(0);
    const raw = dec.decode(body);
    expect(raw).not.toContain('[imaged as rec_');
    expect(raw).not.toContain('pxpipe:fetch');
    expect(info.refetchHonored).toBeUndefined();
    expect(info.refetchDenied).toBeUndefined();
  });

  it('tags each imaged block and appends the protocol note to the end of system', async () => {
    const { body } = await transformRequest(
      makeReq([
        {
          role: 'user',
          content: [{ type: 'tool_result', tool_use_id: 'toolu_a', content: MULTI }],
        },
      ]),
      OPTS,
    );
    const req = parse(body);
    // Tag line rides as text beside the images, inside the tool_result.
    const tr = req.messages[0].content.find((b: any) => b.type === 'tool_result');
    const trText = tr.content
      .filter((b: any) => b.type === 'text')
      .map((b: any) => b.text)
      .join('\n');
    expect(trText).toMatch(/\[imaged as rec_[0-9a-f]{8} · 1200 lines/);
    // Protocol note is the LAST system block — cached prefix unperturbed.
    expect(Array.isArray(req.system)).toBe(true);
    expect(req.system[req.system.length - 1].text).toContain('[[pxpipe:fetch');
    expect(req.system[req.system.length - 1].cache_control).toBeUndefined();
  });

  it('round-trips: sentinel on turn N re-injects verbatim lines on turn N+1', async () => {
    const trMsg = {
      role: 'user',
      content: [{ type: 'tool_result', tool_use_id: 'toolu_a', content: MULTI }],
    };
    // Turn N: model reads the image and learns the block's rec_ id from its tag.
    const first = await transformRequest(makeReq([trMsg]), OPTS);
    const id = taggedId(first.body);

    // Turn N+1: client re-sends history + the sentinel-bearing assistant reply.
    const second = await transformRequest(
      makeReq([
        trMsg,
        { role: 'assistant', content: `need lines: [[pxpipe:fetch ${id} lines 10-12]]` },
        { role: 'user', content: 'continue' },
      ]),
      OPTS,
    );
    expect(second.info.refetchHonored).toBe(1);
    expect(second.info.refetchDenied).toBeUndefined();
    const injected = messageText(second.body, 2);
    // Byte-exact lines from the ORIGINAL (pre-imaging) text.
    expect(injected).toContain(
      `line 10 :: ${'q'.repeat(40)}\nline 11 :: ${'q'.repeat(40)}\nline 12 :: ${'q'.repeat(40)}`,
    );
    expect(injected).toContain(`[pxpipe fetch ${id} lines 10-12 of 1200`);
    expect(second.info.refetchChars).toBeGreaterThan(0);

    // Pure function of the body: same request → byte-identical output.
    const third = await transformRequest(
      makeReq([
        trMsg,
        { role: 'assistant', content: `need lines: [[pxpipe:fetch ${id} lines 10-12]]` },
        { role: 'user', content: 'continue' },
      ]),
      OPTS,
    );
    expect(dec.decode(third.body)).toBe(dec.decode(second.body));
  });

  it('answers an unknown id with a denial note on the target user message', async () => {
    const { body, info } = await transformRequest(
      makeReq([
        {
          role: 'user',
          content: [{ type: 'tool_result', tool_use_id: 'toolu_a', content: MULTI }],
        },
        { role: 'assistant', content: '[[pxpipe:fetch rec_deadbeef lines 1-3]]' },
        { role: 'user', content: 'continue' },
      ]),
      OPTS,
    );
    expect(info.refetchDenied).toBe(1);
    expect(info.refetchHonored).toBeUndefined();
    expect(messageText(body, 2)).toContain('no imaged block with this id');
  });
});
