// Type declarations for @ecs-sdk/core (ecs.mjs).

export declare const DEFAULT_MODEL: 'ibm-granite/granite-4.2-3b';
export declare const CLAIM_VALID: 'VALID';
export declare const CLAIM_STALE: 'STALE';
export declare const HYPOTHESIS_OPEN: 'OPEN';
export declare const HYPOTHESIS_CONFIRMED: 'CONFIRMED';
export declare const HYPOTHESIS_FALSIFIED: 'FALSIFIED';

export type ClaimStatus = 'VALID' | 'STALE';
export type HypothesisStatus = 'OPEN' | 'CONFIRMED' | 'FALSIFIED';
/** [node id, revision] */
export type Ref = readonly [string, number];
/** A node id (resolved to its live revision) or an explicit [id, rev] pair. */
export type DependencyRef = string | Ref;

export type TokenIds = readonly number[] | Uint8Array | Uint32Array;
/** Local, deterministic encoding. Use a separate cache salt per model and codec. */
export interface Tokenizer {
  readonly id?: string;
  encode(text: string): TokenIds;
}
export declare class CodeTokenizer implements Tokenizer {
  readonly id: 'code-v1';
  encode(text: string): Uint32Array;
}
export declare class ByteTokenizer implements Tokenizer {
  readonly id: 'byte';
  encode(text: string): Uint8Array;
}

export declare function byteTokens(text: string): number;
export declare function sha256Hex(...parts: Array<string | Uint8Array>): string;

export interface FactNode {
  readonly id: string;
  readonly rev: number;
  readonly content: string;
  readonly summary: string;
  readonly sourceHash: string;
  readonly tags: readonly string[];
}

export interface InvariantNode {
  readonly id: string;
  readonly rev: number;
  readonly predicateDesc: string;
  readonly tags: readonly string[];
}

export interface HypothesisNode {
  readonly id: string;
  readonly rev: number;
  readonly status: HypothesisStatus;
  readonly evidenceRefs: readonly Ref[];
  readonly falsifyingTrace: string | null;
  readonly description: string;
}

export interface DerivedClaimNode {
  readonly id: string;
  readonly rev: number;
  readonly claim: string;
  readonly requires: readonly Ref[];
  readonly status: ClaimStatus;
  /** [dependency id, pinned rev, observed rev]; observed is 0 when removed, -1 when the upstream is stale or ruled out. */
  readonly staleCauses: readonly (readonly [string, number, number])[];
  readonly confidence: number;
}

export interface InvalidationReceipt {
  readonly changedNodeId: string;
  readonly oldRev: number | null;
  readonly newRev: number | null;
  readonly invalidatedClaimIds: readonly string[];
  readonly invalidatedEdges: readonly (readonly [string, string])[];
  readonly staleCount: number;
}

export declare class EpistemicGraph {
  constructor();
  nodeKind(id: string): 'fact' | 'invariant' | 'hypothesis' | 'claim' | null;
  currentRevision(id: string): number | null;
  upsertFact(id: string, content: string, opts?: { summary?: string; tags?: string[]; rev?: number }): InvalidationReceipt;
  removeFact(id: string): InvalidationReceipt;
  pinInvariant(id: string, predicateDesc: string, opts?: { tags?: string[] }): InvalidationReceipt;
  recordHypothesis(node: {
    id: string;
    status?: HypothesisStatus;
    evidenceRefs?: Ref[];
    falsifyingTrace?: string | null;
    description?: string;
  }): HypothesisNode;
  proposeHypothesis(id: string, description: string, opts?: { evidence?: Ref[] }): HypothesisNode;
  confirmHypothesis(id: string, opts?: { evidence?: Ref[] }): HypothesisNode;
  ruleOut(id: string, opts: { falsifyingTrace: string; description?: string; evidence?: Ref[] }): HypothesisNode;
  isRuledOut(id: string): boolean;
  addClaim(id: string, claim: string, requires: Ref[], opts?: { status?: ClaimStatus; confidence?: number }): DerivedClaimNode;
  reverifyClaim(id: string, claim: string, requires: Ref[]): DerivedClaimNode;
  isClaimFresh(id: string): boolean;
  getFact(id: string): FactNode | null;
  getInvariant(id: string): InvariantNode | null;
  getHypothesis(id: string): HypothesisNode | null;
  getClaim(id: string): DerivedClaimNode | null;
  facts(): FactNode[];
  invariants(): InvariantNode[];
  hypotheses(): HypothesisNode[];
  claims(): DerivedClaimNode[];
  ruledOut(): HypothesisNode[];
  openHypotheses(): HypothesisNode[];
  /** Claims that are VALID and whose whole dependency chain is live. */
  validClaims(): DerivedClaimNode[];
  staleClaims(): DerivedClaimNode[];
  /** Stale claim ids in topological (dependency-first) order. */
  staleCone(): string[];
}

export type PageZone = 'FROZEN_PREFIX' | 'DELTA_TAIL';
export type PageState = 'CACHED' | 'SUPERSEDED' | 'APPEND_DELTA' | 'COMPACTED_WRITE';

export interface PageSlot {
  readonly pageIndex: number;
  readonly tokenStart: number;
  readonly tokenEnd: number;
  readonly zone: PageZone;
  readonly state: PageState;
}

export interface SlabTurnReceipt {
  readonly turnIndex: number;
  readonly compacted: boolean;
  readonly compactionReason: 'none' | 'forced' | 'break_even';
  readonly renderedPrompt: string;
  readonly l0Prefix: string;
  readonly l1Snapshot: string;
  readonly frozenPrefix: string;
  readonly deltaTail: string;
  readonly promptTokens: number;
  /** Longest common token prefix with the previous turn's prompt. */
  readonly cachedTokens: number;
  readonly prefillTokens: number;
  readonly prefixReusePct: number;
  readonly frozenPrefixTokens: number;
  readonly deadTokens: number;
  readonly liveMutableTokens: number;
  readonly pageMap: readonly PageSlot[];
}

export declare class PrefixStableSlab {
  constructor(opts?: { pageSize?: number; frozenBlocks?: Array<[string, string]>; sessionId?: string; tokenizer?: Tokenizer });
  readonly tokenizer: Tokenizer;
  readonly pageSize: number;
  readonly sessionId: string;
  readonly frozenL0Tokens: number;
  readonly deadTokens: number;
  readonly compactionCount: number;
  readonly liveMutableTokens: number;
  /** Stage an append-only revision; returns the revision commitTurn() will assign. */
  put(key: string, content: string): number;
  delete(key: string): number;
  commitTurn(turnText?: string, opts?: { forceCompact?: boolean }): SlabTurnReceipt;
}

export interface KVVramOptions {
  pageSize?: number;
  numLayers?: number;
  numKvHeads?: number;
  headDim?: number;
  dtypeBytes?: number;
}

/** blocks * pageSize * 2 (K and V) * numLayers * numKvHeads * headDim * dtypeBytes */
export declare function kvVramBytesEstimate(blocks: number, opts?: KVVramOptions): number;

export interface KVBlockPlan {
  readonly blockHashes: readonly string[];
  readonly totalTokens: number;
  readonly partialTailTokens: number;
  /** All blocks including a trailing partial block. */
  readonly totalBlocks: number;
  /** Full (hashable) blocks. */
  readonly fullBlocks: number;
  /** Reused blocks that lie wholly inside the frozen prefix. */
  readonly pinnedVramBlocks: number;
  /** Prefix-contiguous blocks whose chained hash matches the previous plan. */
  readonly reusedVramBlocks: number;
  readonly newlyAllocatedBlocks: number;
  readonly reusePct: number;
}

export declare class KVBlockTablePlanner {
  constructor(opts?: { pageSize?: number; cacheSalt?: string; tokenizer?: Tokenizer });
  readonly tokenizer: Tokenizer;
  readonly pageSize: number;
  readonly cacheSalt: string;
  readonly rootHash: string;
  lastHashes: string[];
  /** H_i = sha256(hex(H_{i-1}) || uint32le(token ids of block i)); only full blocks are hashed. */
  blockHashes(prompt: string | TokenIds): string[];
  plan(prompt: string | TokenIds, previousHashes?: readonly string[], opts?: { frozenTokens?: number }): KVBlockPlan;
  kvVramBytesEstimate(blocks: number, opts?: Omit<KVVramOptions, 'pageSize'>): number;
}

export interface NextFalsifiableProbe {
  readonly probeId: string;
  readonly action: string;
  readonly expectedSignal: string;
  readonly falsifiesIf: string;
  readonly targetHypothesisId: string | null;
}

export interface HandoverCapsule {
  readonly capsuleId: string;
  readonly budgetTokens: number;
  readonly totalTokens: number;
  readonly invariants: readonly InvariantNode[];
  readonly ruledOut: readonly HypothesisNode[];
  readonly liveFacts: readonly { id: string; rev: number; summary: string }[];
  readonly factRevisions: Readonly<Record<string, number>>;
  readonly validClaims: readonly DerivedClaimNode[];
  readonly staleInvalidatedIds: readonly string[];
  readonly nextProbe: NextFalsifiableProbe | null;
  readonly renderedPrompt: string;
  readonly capsuleHash: string;
}

export interface HandoverOptions {
  budgetTokens?: number;
  nextAction?: string | null;
  expectedSignal?: string;
  falsifiesIf?: string;
  targetHypothesisId?: string | null;
}

export declare function compileHandoverCapsule(
  graph: EpistemicGraph,
  opts?: HandoverOptions & { capsuleId?: string },
): HandoverCapsule;

export interface ECSTurnBundle {
  readonly sessionId: string;
  readonly turnIndex: number;
  readonly prompt: string;
  readonly l0Prefix: string;
  readonly l1Snapshot: string;
  readonly frozenPrefix: string;
  readonly deltaTail: string;
  readonly blockHashes: readonly string[];
  readonly pageSize: number;
  readonly kv: {
    readonly pinned: number;
    readonly reused: number;
    readonly newlyAllocated: number;
    readonly total: number;
    readonly reusedVramBytes: number;
  };
  readonly slab: SlabTurnReceipt;
  readonly validClaims: readonly DerivedClaimNode[];
  readonly staleClaimIds: readonly string[];
  readonly ruledOut: readonly HypothesisNode[];
}

export type VerifierResult = boolean | [boolean, string];
export type BatchVerifier = (sharedPrefix: string, suffixes: string[]) => VerifierResult[];
export type AsyncBatchVerifier = (sharedPrefix: string, suffixes: string[]) => VerifierResult[] | Promise<VerifierResult[]>;

export interface ComputeVerificationReceipt {
  readonly staleConeSize: number;
  readonly totalClaims: number;
  readonly prunedValidClaims: number;
  readonly verified: string[];
  /** Refuted claims; each is also recorded as `refuted:<id>` in the RuledOut ledger. */
  readonly falsified: string[];
  /** Claims left STALE because an upstream was refuted, removed or ruled out. */
  readonly quarantined: string[];
  /** One batched verifier call per wave. */
  readonly waves: string[][];
  readonly reasons: Record<string, string>;
  readonly batchCalls: number;
}

export declare class InvalidSnapshot extends Error {}
export declare class StoreConflict extends Error {}
export type Source = string | Uint8Array;
export interface ChangeReport {
  changed: [string, number][];
  stale_cone: string[];
}
export interface TestReceipt {
  passed: boolean;
  trace?: string;
  hypothesisId?: string;
  description?: string;
  invariants?: Record<string, string>;
}
export declare class ECS {
  /** Node 22.13+ with node:sqlite. Use the provided tx handle in a transaction. */
  static open(path: string, options?: {
    sessionId?: string;
    budgetTokens?: number;
    pageSize?: number;
    cacheSalt?: string;
    tokenizer?: Tokenizer & { readonly id: string };
  }): ECS;
  readonly storeRevision: number;
  readonly storePath: string | null;
  refresh(): number;
  close(): void;
  transaction<T>(fn: (tx: ECS) => T): T;
  syncFiles(files: Record<string, Source | null>, options?: {
    snapshot?: boolean;
    symbols?: Record<string, Record<string, Source>>;
  }): ChangeReport;
  recordTest(name: string, receipt: TestReceipt): ChangeReport;
  constructor(opts?: {
    sessionId?: string;
    budgetTokens?: number;
    pageSize?: number;
    frozenBlocks?: Array<[string, string]>;
    cacheSalt?: string;
    tokenizer?: Tokenizer;
  });
  readonly tokenizer: Tokenizer;
  readonly sessionId: string;
  readonly budgetTokens: number;
  readonly graph: EpistemicGraph;
  readonly slab: PrefixStableSlab;
  readonly planner: KVBlockTablePlanner;
  pinInvariant(id: string, predicateDesc: string, opts?: { tags?: string[] }): InvalidationReceipt;
  observeFact(id: string, content: string, opts?: { summary?: string; tags?: string[] }): {
    readonly receipt: InvalidationReceipt;
    readonly rev: number;
    readonly changed: boolean;
  };
  deriveClaim(id: string, claim: string, opts: { dependsOn: DependencyRef[]; confidence?: number }): DerivedClaimNode;
  proposeHypothesis(id: string, description: string, opts?: { evidence?: DependencyRef[] }): HypothesisNode;
  confirmHypothesis(id: string, opts?: { evidence?: DependencyRef[] }): HypothesisNode;
  ruleOut(id: string, opts: { falsifyingTrace: string; description?: string; evidence?: DependencyRef[] }): HypothesisNode;
  /** Wrap a deterministic tool so each result is ingested as a new revision of `factId`. */
  tool<A extends unknown[], R>(factId: string, fn: (...args: A) => R): (...args: A) => R;
  stepPrompt(opts?: { query?: string; includeEpistemicFooter?: boolean }): ECSTurnBundle;
  staleCone(): string[];
  reverifyStale(verifierFn: BatchVerifier): ComputeVerificationReceipt;
  reverifyStaleAsync(verifierFn: AsyncBatchVerifier): Promise<ComputeVerificationReceipt>;
  handover(opts?: HandoverOptions): HandoverCapsule;
}

export interface AnthropicPayload {
  system: Array<{ type: 'text'; text: string; cache_control?: { type: 'ephemeral' } }>;
  messages: Array<{ role: 'user'; content: Array<{ type: 'text'; text: string }> }>;
}

export declare function toAnthropicMessages(bundle: ECSTurnBundle | HandoverCapsule): AnthropicPayload;
export declare function toOpenAIMessages(bundle: ECSTurnBundle | HandoverCapsule): {
  messages: Array<{ role: 'system' | 'user'; content: string }>;
};
export declare function toGeminiContents(bundle: ECSTurnBundle | HandoverCapsule): {
  cachedContentPrefix: string;
  deltaTailContents: Array<{ role: 'user'; parts: Array<{ text: string }> }>;
};
export declare function toVllmGraniteRequest(
  bundle: ECSTurnBundle | HandoverCapsule,
  opts?: { model?: string; maxTokens?: number },
): {
  model: string;
  prompt: string;
  max_tokens: number;
  temperature: number;
  cache_salt?: string;
  metadata: Record<string, unknown>;
};
