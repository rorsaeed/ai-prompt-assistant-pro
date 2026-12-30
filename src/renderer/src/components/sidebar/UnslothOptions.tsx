import { useState } from 'react'
import { UNSLOTH_PROVIDER_ID } from '@shared/config'
import { useConfigStore } from '../../stores/config'
import { ConfirmDialog } from '../ui/ConfirmDialog'
import { Checkbox } from '../ui/controls'

/**
 * Unsloth Studio's two choices on its API Settings card, drawn under its key and address
 * wherever API Settings is (the dialog and the Settings page). Both write through the ordinary
 * config patch.
 *
 * *Unload model after response* asks Studio to free the model's memory after each reply. Studio
 * only admits that from a full-access key, and loads the model again for the next reply only while
 * its own *Switch model by request* is on, so the hint says both.
 *
 * *Allow Unsloth's server tools* lets Studio run its own web search and code execution while it
 * answers. They run on this computer, in every request through Unsloth, and
 * no card of the app's ever asks first, so turning it on asks in plain words; turning it off asks
 * nothing. Off, every request says `enable_tools: false`.
 */

export const UNSLOTH_UNLOAD_LABEL = 'Unload model after response'

export const UNSLOTH_UNLOAD_HINT =
  'Frees the model’s memory after each reply. Needs a full-access key, and Unsloth Studio’s “Model auto-switch” (Settings › API) turned on so the next reply can load it again.'

export const UNSLOTH_SERVER_TOOLS_LABEL = 'Allow Unsloth’s server tools'

export const UNSLOTH_SERVER_TOOLS_HINT =
  'Lets Unsloth Studio search the web and run code itself while it answers, without asking first. Off, the app asks it not to.'

/** The confirmation before Unsloth's server tools are switched on. */
export const UNSLOTH_SERVER_TOOLS_CONFIRM_TEXT =
  'Unsloth Studio will be allowed to search the web and run code on this computer while it answers, in every request through Unsloth. Neither the app nor Studio asks before each call: the app shows no card, and it tells Studio not to ask either, since Studio can ask only in its own window. Studio runs code in its sandbox where that works on this computer, and on its software safeguards otherwise; the app never asks for its Full access. You are responsible for what runs. A Studio started with --disable-tools keeps them off whatever this says.'

export function UnslothOptions(): React.JSX.Element {
  const unload = useConfigStore((s) => s.config?.providers[UNSLOTH_PROVIDER_ID]?.unload_after_response ?? false)
  const serverTools = useConfigStore((s) => s.config?.providers[UNSLOTH_PROVIDER_ID]?.unsloth_server_tools ?? false)
  const patch = useConfigStore((s) => s.patch)
  const [confirming, setConfirming] = useState(false)
  return (
    <>
      <Checkbox
        testId="unsloth-unload"
        checked={unload}
        onChange={(next) => void patch({ unslothUnloadAfterResponse: next })}
        label={
          <span>
            {UNSLOTH_UNLOAD_LABEL}
            <span className="api-hint">{UNSLOTH_UNLOAD_HINT}</span>
          </span>
        }
      />
      <Checkbox
        testId="unsloth-server-tools"
        checked={serverTools}
        onChange={(next) => {
          if (next) setConfirming(true)
          else void patch({ unslothServerTools: false })
        }}
        label={
          <span>
            {UNSLOTH_SERVER_TOOLS_LABEL}
            <span className="api-hint">{UNSLOTH_SERVER_TOOLS_HINT}</span>
          </span>
        }
      />
      <ConfirmDialog
        open={confirming}
        title="Allow Unsloth’s server tools?"
        label="Allow Unsloth’s server tools"
        message={UNSLOTH_SERVER_TOOLS_CONFIRM_TEXT}
        confirmLabel="Allow"
        testId="unsloth-server-tools-confirm-dialog"
        confirmTestId="unsloth-server-tools-confirm"
        stacked
        onCancel={() => setConfirming(false)}
        onConfirm={() => {
          setConfirming(false)
          void patch({ unslothServerTools: true })
        }}
      />
    </>
  )
}
