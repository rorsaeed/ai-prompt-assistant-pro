import { readFile } from 'node:fs/promises'
import { extname } from 'node:path'

import type { Message } from '@shared/models'

/**
 * Request-body shaping. Each formatter is a direct port of the corresponding
 * Message formatting per provider, including the "images only on the last
 * user message" rule and the assistant-uses-displayContent rule.
 */

export async function encodeImage(path: string): Promise<string> {
  const bytes = await readFile(path)
  return bytes.toString('base64')
}

/**
 * `APIClient._getMimeType` resolves through the
 * `mime` package first and falls back to a static table. The extension table
 * below covers every type Chat can attach.
 */
const MIME_BY_EXTENSION: Record<string, string> = {
  '.png': 'image/png',
  '.jpg': 'image/jpeg',
  '.jpeg': 'image/jpeg',
  '.webp': 'image/webp',
  '.gif': 'image/gif',
  '.bmp': 'image/bmp',
  '.tif': 'image/tiff',
  '.tiff': 'image/tiff',
  '.mp4': 'video/mp4',
  '.avi': 'video/x-msvideo',
  '.mov': 'video/quicktime',
  '.mkv': 'video/x-matroska',
  '.webm': 'video/webm',
  '.flv': 'video/x-flv',
  '.wmv': 'video/x-ms-wmv',
  '.m4v': 'video/x-m4v'
}

export function mimeTypeForPath(path: string): string {
  return MIME_BY_EXTENSION[extname(path).toLowerCase()] ?? 'application/octet-stream'
}

/**
 * `LangChainAdapter._mimeForPath` — narrower than
 * `_getMimeType` and defaults to jpeg. Preserved as its own function because
 * the LangChain-routed path uses it and the divergence is observable.
 */
export function langChainMimeForPath(path: string): string {
  const lower = path.toLowerCase()
  if (lower.endsWith('.png')) return 'image/png'
  if (lower.endsWith('.webp')) return 'image/webp'
  if (lower.endsWith('.bmp')) return 'image/bmp'
  return 'image/jpeg'
}

function lastUserMessage(messages: readonly Message[]): Message | undefined {
  for (let i = messages.length - 1; i >= 0; i -= 1) {
    const message = messages[i]
    if (message && message.role === 'user') return message
  }
  return undefined
}

function bodyFor(message: Message): string {
  return message.role === 'assistant' ? message.displayContent : message.content
}

export type OpenAiMessage =
  | { role: string; content: string }
  | {
      role: string
      content: ({ type: 'text'; text: string } | {
        type: 'image_url'
        image_url: { url: string }
      })[]
    }

/** `APIClient._formatMessagesOpenAI`. */
export async function formatMessagesOpenAi(
  messages: readonly Message[],
  imagePaths: readonly string[] | null
): Promise<OpenAiMessage[]> {
  const last = lastUserMessage(messages)
  const formatted: OpenAiMessage[] = []

  for (const message of messages) {
    if (
      message.role === 'user' &&
      message === last &&
      imagePaths !== null &&
      imagePaths.length > 0
    ) {
      const parts: (
        | { type: 'text'; text: string }
        | { type: 'image_url'; image_url: { url: string } }
      )[] = [{ type: 'text', text: message.content }]
      for (const path of imagePaths) {
        const base64 = await encodeImage(path)
        const mimeType = mimeTypeForPath(path)
        parts.push({
          type: 'image_url',
          image_url: { url: `data:${mimeType};base64,${base64}` }
        })
      }
      formatted.push({ role: message.role, content: parts })
    } else {
      formatted.push({ role: message.role, content: bodyFor(message) })
    }
  }

  return formatted
}

export interface OllamaMessage {
  role: string
  content: string
  images?: string[]
}

/** `APIClient._formatMessagesOllama`. */
export async function formatMessagesOllama(
  messages: readonly Message[],
  imagePaths: readonly string[] | null
): Promise<OllamaMessage[]> {
  const last = lastUserMessage(messages)
  const formatted: OllamaMessage[] = []

  for (const message of messages) {
    const entry: OllamaMessage = { role: message.role, content: bodyFor(message) }
    if (
      message.role === 'user' &&
      message === last &&
      imagePaths !== null &&
      imagePaths.length > 0
    ) {
      const images: string[] = []
      for (const path of imagePaths) images.push(await encodeImage(path))
      entry.images = images
    }
    formatted.push(entry)
  }

  return formatted
}

export interface GoogleContent {
  role: string
  parts: Record<string, unknown>[]
}

/**
 * `APIClient._formatMessagesGoogle`. Merges
 * consecutive same-role messages, attaches media to the **last** content block
 * when that block is a user turn, and prepends the system prompt as the first
 * part of the first user block.
 */
export async function formatMessagesGoogle(
  messages: readonly Message[],
  imagePaths: readonly string[] | null,
  fileFiles: readonly { uri: string; mimeType: string }[] | null
): Promise<GoogleContent[]> {
  const formatted: GoogleContent[] = []
  let systemPrompt: string | null = null

  for (const message of messages) {
    if (message.role === 'system') {
      systemPrompt = message.content
      break
    }
  }

  let lastRole: string | null = null
  let currentParts: Record<string, unknown>[] | null = null

  for (const message of messages) {
    if (message.role === 'system') continue
    const role = message.role === 'assistant' ? 'model' : 'user'

    if (role === lastRole && currentParts !== null) {
      currentParts.push({ text: bodyFor(message) })
    } else {
      if (currentParts !== null && lastRole !== null) {
        formatted.push({ role: lastRole, parts: currentParts })
      }
      currentParts = [{ text: bodyFor(message) }]
      lastRole = role
    }
  }

  if (currentParts !== null && lastRole !== null) {
    const hasImages = imagePaths !== null && imagePaths.length > 0
    const hasFiles = fileFiles !== null && fileFiles.length > 0
    if (lastRole === 'user' && (hasImages || hasFiles)) {
      if (imagePaths !== null) {
        for (const path of imagePaths) {
          const base64 = await encodeImage(path)
          currentParts.push({
            inline_data: { mime_type: mimeTypeForPath(path), data: base64 }
          })
        }
      }
      if (fileFiles !== null) {
        for (const file of fileFiles) {
          currentParts.push({
            file_data: { file_uri: file.uri, mime_type: file.mimeType }
          })
        }
      }
    }
    formatted.push({ role: lastRole, parts: currentParts })
  }

  if (systemPrompt !== null && formatted.length > 0) {
    const firstUser = formatted.find((c) => c.role === 'user')
    if (firstUser) firstUser.parts.unshift({ text: systemPrompt })
  }

  return formatted
}

export interface AnthropicMessage {
  role: 'user' | 'assistant'
  content:
    | string
    | (
        | { type: 'text'; text: string }
        | {
            type: 'image'
            source: { type: 'base64'; media_type: string; data: string }
          }
      )[]
}

/**
 * Anthropic Messages API shaping, matching what LangChain's `ChatAnthropic`
 * emits for the same `ChatMessage` list: system turns are hoisted out of the
 * array, and images ride on the last user turn as base64 source blocks.
 */
export async function formatMessagesAnthropic(
  messages: readonly Message[],
  imagePaths: readonly string[] | null
): Promise<{ system: string | null; messages: AnthropicMessage[] }> {
  const last = lastUserMessage(messages)
  const systemParts: string[] = []
  const out: AnthropicMessage[] = []

  for (const message of messages) {
    if (message.role === 'system') {
      systemParts.push(message.content)
      continue
    }
    const role: 'user' | 'assistant' = message.role === 'assistant' ? 'assistant' : 'user'
    if (role === 'user' && message === last && imagePaths !== null && imagePaths.length > 0) {
      const content: AnthropicMessage['content'] = [
        { type: 'text', text: message.content }
      ]
      for (const path of imagePaths) {
        content.push({
          type: 'image',
          source: {
            type: 'base64',
            media_type: langChainMimeForPath(path),
            data: await encodeImage(path)
          }
        })
      }
      out.push({ role, content })
    } else {
      out.push({ role, content: bodyFor(message) })
    }
  }

  return { system: systemParts.length > 0 ? systemParts.join('\n') : null, messages: out }
}

/**
 * The Google shape LangChain produces: a separate `systemInstruction` rather
 * than the system text prepended into the first user turn. The two differ, and
 * both exist in the original depending on whether the request took the
 * LangChain route or the custom route
 * — reproduced rather than unified.
 */
export async function formatMessagesGoogleLangChain(
  messages: readonly Message[],
  imagePaths: readonly string[] | null
): Promise<{ systemInstruction: { parts: { text: string }[] } | null; contents: GoogleContent[] }> {
  const last = lastUserMessage(messages)
  const systemParts: string[] = []
  const contents: GoogleContent[] = []

  for (const message of messages) {
    if (message.role === 'system') {
      systemParts.push(message.content)
      continue
    }
    const role = message.role === 'assistant' ? 'model' : 'user'
    const parts: Record<string, unknown>[] = [{ text: bodyFor(message) }]
    if (role === 'user' && message === last && imagePaths !== null && imagePaths.length > 0) {
      for (const path of imagePaths) {
        parts.push({
          inline_data: {
            mime_type: langChainMimeForPath(path),
            data: await encodeImage(path)
          }
        })
      }
    }
    contents.push({ role, parts })
  }

  return {
    systemInstruction:
      systemParts.length > 0 ? { parts: [{ text: systemParts.join('\n') }] } : null,
    contents
  }
}
