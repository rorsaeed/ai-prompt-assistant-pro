import { writeGgufFile, type GgufWriteValue } from './gguf-writer'

/**
 * the user's own GGUF files as the tests write them: small synthetic files whose headers classify as was
 * found real ones (a language model with its architecture, both lengths and a chat template, and at least one tensor;
 * a projector of a width), written into a test's own temp folder. No test opens a real model or another app's folder.
 */

export interface OwnModelSpec {
  readonly name?: string | null
  readonly architecture?: string
  readonly contextLength?: number
  readonly embeddingLength?: number
  /** The chat template; null writes none (then the file is not offered: the measured rule). */
  readonly template?: string | null
  /** Bytes after the header, standing for tensor data (the file's size). */
  readonly padBytes?: number
  /** `split.no` / `split.count`, for a split set's part. */
  readonly split?: { readonly index: number; readonly count: number }
}

/** A language model llama.cpp can run, by the pairing rules: `qwen35`, 131,072 tokens trained, 2,560 wide, a thinking template. */
export async function writeOwnModel(path: string, spec: OwnModelSpec = {}): Promise<{ size: number }> {
  const architecture = spec.architecture ?? 'qwen35'
  const metadata: (readonly [string, GgufWriteValue])[] = [['general.architecture', { type: 'string', value: architecture }]]
  if (spec.name !== null) metadata.push(['general.name', { type: 'string', value: spec.name ?? 'Test Lantern 4B' }])
  metadata.push(['general.file_type', { type: 'u32', value: 15 }])
  metadata.push([`${architecture}.context_length`, { type: 'u32', value: spec.contextLength ?? 131_072 }])
  metadata.push([`${architecture}.embedding_length`, { type: 'u32', value: spec.embeddingLength ?? 2560 }])
  if (spec.split !== undefined) {
    metadata.push(['split.no', { type: 'u16', value: spec.split.index }])
    metadata.push(['split.count', { type: 'u16', value: spec.split.count }])
  }
  const template = spec.template === undefined ? '{% if enable_thinking %}<think>{% endif %}{{ messages }}' : spec.template
  if (template !== null) metadata.push(['tokenizer.chat_template', { type: 'string', value: template }])
  const written = await writeGgufFile(path, { tensorCount: 1, metadata, padBytes: spec.padBytes ?? 256 })
  return { size: written.size }
}

/** A vision projector of `width` (its `clip.vision.projection_dim`), of Qwen's measured family by default. */
export async function writeOwnProjector(path: string, width = 2560, projectorType = 'qwen3vl_merger'): Promise<{ size: number }> {
  const written = await writeGgufFile(path, {
    tensorCount: 1,
    metadata: [
      ['general.architecture', { type: 'string', value: 'clip' }],
      ['general.type', { type: 'string', value: 'mmproj' }],
      ['general.file_type', { type: 'u32', value: 1 }],
      ['clip.projector_type', { type: 'string', value: projectorType }],
      ['clip.has_vision_encoder', { type: 'bool', value: true }],
      ['clip.vision.projection_dim', { type: 'u32', value: width }]
    ],
    padBytes: 128
  })
  return { size: written.size }
}
