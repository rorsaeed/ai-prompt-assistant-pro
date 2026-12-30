import { BlockIcon, CheckCircleIcon, DownloadIcon, ErrorIcon, MemoryIcon, RemoveCircleOutlineIcon, ScheduleIcon } from '../icons'
import type { LocalModelStateKind } from './local-enhancer-model-list'

/** The glyph of where a Built-in AI · Text model stands; its words are always beside it. */
export function LocalModelStateGlyph({ kind }: { kind: LocalModelStateKind }): React.JSX.Element {
  switch (kind) {
    case 'loaded':
      return <MemoryIcon size={14} />
    case 'here':
      return <CheckCircleIcon size={14} />
    case 'blocked':
    case 'failed':
      return <ErrorIcon size={14} />
    case 'downloading':
    case 'away':
      return <DownloadIcon size={14} />
    case 'waiting':
      return <ScheduleIcon size={14} />
    case 'partial':
      return <RemoveCircleOutlineIcon size={14} />
    case 'unavailable':
      return <BlockIcon size={14} />
  }
}
