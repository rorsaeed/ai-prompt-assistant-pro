import { Dialog, DialogBody, DialogTitle } from '../ui/Dialog'
import { Badge, FilledButton, IconButton, OutlinedButton, type BadgeTone } from '../ui/controls'
import { showSnackbar } from '../ui/Snackbar'
import {
  CloseIcon,
  CloudIcon,
  ContentCopyIcon,
  DownloadIcon,
  KeyIcon,
  MemoryIcon,
  ModelTrainingIcon,
  TerminalIcon
} from '../icons'

/**
 * The shown as a dialog
 * capped at 680×720 exactly as `RecommendedModelsScreen.show` does
 * (`:13-22`).
 *
 * Six local vision models with their VRAM tier, an LM Studio link and a
 * copyable `ollama pull` line, then the Google Gemini card and its API-key
 * button. Every model and every string is the original's.
 *
 * Neither prototype draws this dialog, so it takes each design's manner: the
 * kit's head with a close button (Escape and the barrier still close it), each model a card
 * in the design's edge, the command in a sunken well with the kit's copy button, and the
 * Gemini card on the accent's softest fill. The VRAM tiers read status tokens (`vramTier`).
 */

const LM_STUDIO_URL = 'https://lmstudio.ai'
const GEMINI_KEY_URL = 'https://aistudio.google.com/app/api-keys'

interface ModelCard {
  name: string
  vram: string
  description: string
  ollamaCommand: string
}

const MODELS: readonly ModelCard[] = [
  {
    name: 'Llama JoyCaption Alpha One',
    vram: '12GB+',
    description:
      'Best for system prompt builder. Excellent at following detailed instructions.',
    ollamaCommand: 'ollama pull llama-joycaption-alpha-one-hf-llava'
  },
  {
    name: 'Gemma 3 27B',
    vram: '24GB+',
    description: 'High-quality vision model with excellent understanding of complex scenes.',
    ollamaCommand: 'ollama pull gemma3:27b'
  },
  {
    name: 'Gemma 3 12B',
    vram: '8GB+',
    description: 'Balanced performance and quality. Great for most use cases.',
    ollamaCommand: 'ollama pull gemma3:12b'
  },
  {
    name: 'Gemma 3 4B',
    vram: '4GB+',
    description: 'Lightweight model for lower-end hardware. Still provides good results.',
    ollamaCommand: 'ollama pull gemma3:4b'
  },
  {
    name: 'Qwen2.5-VL-7B',
    vram: '8GB+',
    description: 'Excellent at detailed image analysis and following instructions.',
    ollamaCommand: 'ollama pull qwen2.5-vl:7b'
  },
  {
    name: 'LLaVA 1.6',
    vram: '8GB+',
    description: 'Popular open-source vision model with good general-purpose capabilities.',
    ollamaCommand: 'ollama pull llava:latest'
  }
]

const GEMINI_MODELS: readonly string[] = [
  'gemini-3-pro-preview',
  'gemini-3-flash-preview',
  'gemini-2.5-pro',
  'gemini-2.5-flash',
  'gemini-2.5-flash-lite'
]

/** The three VRAM tiers. */
export type VramTier = 'heavy' | 'mid' | 'light'

/**
 * `_buildModelCard`'s VRAM tier: amber at 16GB and
 * above, orange at 12GB, green below that. Each Material swatch is now the status token
 * nearest its hue (amber the warning colour, orange the danger colour, green the success
 * colour), so the three tiers stay distinct and their text meets AA in every theme
 */
export function vramTier(vram: string): VramTier {
  if (vram.includes('24') || vram.includes('16')) return 'heavy'
  if (vram.includes('12')) return 'mid'
  return 'light'
}

const TIER_TONE: Record<VramTier, BadgeTone> = {
  heavy: 'warning',
  mid: 'danger',
  light: 'success'
}

function ModelRow({ model }: { model: ModelCard }): React.JSX.Element {
  const tier = vramTier(model.vram)
  return (
    <div className="gd-model gd-card" data-tier={tier} data-testid={`recommended-model-${model.ollamaCommand}`}>
      {/* `StitchTheme.accentBar` — the VRAM tier stripe. */}
      <div className="gd-model-stripe" aria-hidden="true" />
      <div className="gd-model-body">
        <div className="gd-model-head">
          <h3 className="gd-model-name">{model.name}</h3>
          <Badge tone={TIER_TONE[tier]} testId={`recommended-model-vram-${model.ollamaCommand}`}>
            <MemoryIcon size={12} />
            {model.vram}
          </Badge>
        </div>
        <p className="gd-model-desc">{model.description}</p>
        <div className="gd-model-actions">
          <OutlinedButton
            size="sm"
            className="shrink-0"
            onClick={() => void window.api.shell.openExternal(LM_STUDIO_URL)}
          >
            <DownloadIcon size={16} />
            LM Studio
          </OutlinedButton>
          <div className="gd-command" dir="ltr">
            <TerminalIcon size={14} className="shrink-0" />
            <code>{model.ollamaCommand}</code>
            <IconButton
              size="sm"
              label={`Copy ${model.ollamaCommand}`}
              tooltip="Copy"
              data-testid={`recommended-model-copy-${model.ollamaCommand}`}
              onClick={() => {
                void navigator.clipboard.writeText(model.ollamaCommand)
                showSnackbar('Copied to clipboard')
              }}
            >
              <ContentCopyIcon size={14} />
            </IconButton>
          </div>
        </div>
      </div>
    </div>
  )
}

export function RecommendedModelsDialog({
  open,
  onClose
}: {
  open: boolean
  onClose: () => void
}): React.JSX.Element {
  return (
    <Dialog
      open={open}
      onClose={onClose}
      label="Recommended Models"
      maxWidth={680}
      maxHeight={720}
      testId="recommended-models-dialog"
    >
      <div className="gd-head">
        <span className="gd-tile" aria-hidden="true">
          <ModelTrainingIcon size={22} />
        </span>
        <div className="gd-head-text">
          <DialogTitle>Recommended Vision Models</DialogTitle>
          <p className="gd-sub">Download via LM Studio or Ollama</p>
        </div>
        <IconButton label="Close" data-testid="recommended-models-close" onClick={onClose}>
          <CloseIcon size={18} />
        </IconButton>
      </div>
      <DialogBody>
        <div className="gd-models">
          {MODELS.map((model) => (
            <ModelRow key={model.ollamaCommand} model={model} />
          ))}
        </div>

        <div className="gd-gemini gd-card" data-testid="recommended-models-gemini">
          <div className="flex items-center gap-3">
            <span className="gd-tile" aria-hidden="true">
              <CloudIcon size={20} />
            </span>
            <div className="min-w-0 flex-1">
              <h3 className="gd-model-name">Google Gemini Models</h3>
              <p className="gd-sub mt-0">Cloud API — supports image &amp; video analysis</p>
            </div>
          </div>

          <p className="gd-label-strong">Available Models:</p>
          <ul className="gd-gemini-list">
            {GEMINI_MODELS.map((model) => (
              <li key={model}>
                <span aria-hidden="true" className="gd-dot" />
                <span dir="ltr">{model}</span>
              </li>
            ))}
          </ul>

          <FilledButton
            data-testid="recommended-models-get-key"
            onClick={() => void window.api.shell.openExternal(GEMINI_KEY_URL)}
          >
            <KeyIcon size={18} />
            Get API Key
          </FilledButton>
        </div>
      </DialogBody>
    </Dialog>
  )
}
