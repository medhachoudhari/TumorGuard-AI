export type StatusKind = 'implemented' | 'tested-synthetic' | 'developing' | 'human';
const LABEL: Record<StatusKind, string> = {
  implemented: 'Implemented',
  'tested-synthetic': 'Implemented · synthetic tests only',
  developing: 'In development',
  human: 'Human step',
};
export function Status({ kind, children }: { kind: StatusKind; children?: React.ReactNode }) {
  return <span className={`lp-status lp-status-${kind}`}><i aria-hidden />{children ?? LABEL[kind]}</span>;
}
