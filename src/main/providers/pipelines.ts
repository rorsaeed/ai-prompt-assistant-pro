import type { Message } from '@shared/models'

import { parseThinkingContent } from '@shared/thinking'
import type { ApiClient } from './api-client'

/**
 * Chat's multi-step pipelines: the co-creator's analyzer and its refinement.
 *
 * They live in MAIN because every step issues its own credentialed request; the
 * renderer supplies intent only.
 */

function msg(id: string, role: string, content: string): Message {
  return { id, role, content, displayContent: content }
}

// ══════════════════════════════════════════════════════════
// Proactive Co-Creator
// ══════════════════════════════════════════════════════════

export type CoCreatorMode = 'image' | 'video' | 'story'

/** Proactiveness is fixed at `medium` on every Chat call site. */
const PROACTIVENESS_ANALYZE =
  'BALANCED MODE: Extract explicit entities and attributes, and infer reasonable defaults for missing critical attributes (like lighting or camera angle) to make a complete scene.'
const IMPLICIT_ENTITIES_RULE =
  '**Implicit Entities:** You may add 1-2 implicit entities that naturally and obviously belong in the scene.'
const INFERENCE_RULE =
  '**Inference Rule (Global Diversity):** If a mandatory attribute is not mentioned, infer a reasonable default based on context. Reflect global diversity in your inferred values (e.g., diverse races/ethnicities, cuisines).'
const RELATIONSHIP_RULE =
  '**Infer Missing Connections:** Infer obvious missing connections (e.g., basic spatial relationships) that make the scene coherent.'
const PROACTIVENESS_CLARIFY =
  'BALANCED MODE: Ask about missing technical details and offer a few creative suggestions that stay close to the original prompt\'s intent.'
const PROACTIVENESS_REFINE =
  'BALANCED MODE: Apply the edits smoothly. You may slightly adjust wording for flow, but keep the core meaning intact. DO NOT add unrequested details.'

const UNIVERSAL_ENTITY_INSTRUCTIONS = `
- **Humans:** For ANY human character, you **MUST** include these attributes: race/ethnicity, skin_tone, gender, age, hair_style, clothing_style (specific culture or fashion), facial_expression.
- **Animals (Cats, Dogs, etc.):** For ANY animal, you **MUST** include: specific_breed (e.g. Tabby, Golden Retriever), coat_color/pattern, age_stage (kitten, puppy, adult, senior), size, temperament.
- **Objects (including Food/Meal):** Include: material, primary_color, condition, size, texture, cuisine_type (if food), cultural_origin.
- **Locations:** Include: lighting_type, ambient_noise, temperature_vibe, architectural_style, geographic_region.
`

function modeSpecificInstructions(mode: CoCreatorMode): string {
  if (mode === 'image') {
    return `
- **The Image Entity:** Always include an entity named "The Image". Required Attributes: weather, location, time of day, atmosphere, camera angle, image style.
`
  }
  if (mode === 'video') {
    return `
- **The Video Entity:** Always include an entity named "The Video". Required Attributes: camera_movement, lighting, atmosphere, video_style, pacing, duration_feel.
`
  }
  return `
- **The Story Entity:** Always include an entity named "The Story". Required Attributes: genre, tone, narrative_perspective, pacing, central_conflict.
`
}

export function buildAnalyzePrompt(
  prompt: string,
  mode: CoCreatorMode,
  hasImages: boolean
): string {
  const imageContextInstruction = hasImages
    ? `Reference image(s) have been provided. TREAT THE IMAGES AS THE SOURCE OF TRUTH for the current state of the scene.
- Map all visible entities, their relationships, and their visual attributes (especially race, breed, colors) accurately from the images.
- Use the text prompt to identify INTENDED CHANGES or additions to this image state.`
    : 'Analyze the text prompt to identify entities and their attributes.'

  return `
Analyze the prompt ${hasImages ? 'and reference images' : ''} and generate a complete **Belief Graph** representing the scene or story.
Identify all entities, their detailed attributes, and their relationships.

${imageContextInstruction}

${PROACTIVENESS_ANALYZE}

### ENTITY RULES:
1.  **Core Entities:** Identify the core entities (objects, characters, setting).
2.  **Absent Entities:** DO NOT extract entities that the prompt explicitly states are NOT present (e.g., "no party tables", "without sunlight"). Ignore them completely.
3.  ${IMPLICIT_ENTITIES_RULE}
4.  **Explicit vs Implicit:**
    - If an entity is clearly stated in the prompt, set \`presence_in_prompt\` to \`true\`.
    - If you inferred it (e.g., a "table" in a "dining room" scene, but the prompt didn't mention a table), set \`presence_in_prompt\` to \`false\`.
5.  **No Massive Strings:** DO NOT output any base64 strings, image data, or excessively long strings. Keep all descriptions and attribute values concise.

### CRITICAL ATTRIBUTE RULES:
Attributes are the most important part of the graph. You must be specific and proactive.
1.  **Existence:** For EVERY entity, you **MUST** include an attribute named 'existence' (value "true" or "false").
2.  **No Meta-Attributes:** DO NOT create attributes that describe the graph structure or prompt status (e.g., 'presence_in_prompt', 'explicit', 'implicit', 'absent', 'mentioned'). These are structural properties of the schema, not visual attributes of the entity.
3.  **Mandatory Category Attributes:**
    ${UNIVERSAL_ENTITY_INSTRUCTIONS}
4.  **Mode Specific Scene Attributes:**
    ${modeSpecificInstructions(mode)}
5.  ${INFERENCE_RULE}
6.  **Candidates:** For EVERY attribute, provide 2-3 plausible alternative candidate values as a list of strings. The first value should be the most likely/current one.

### RELATIONSHIP RULES:
1.  ${RELATIONSHIP_RULE}
2.  **Explicit vs Implicit:**
    - If a relationship is clearly stated in the prompt, set \`presence_in_prompt\` to \`true\`.
    - If you inferred it (e.g., "a cat and a dog" implies they are "near" each other, but the prompt didn't say it), set \`presence_in_prompt\` to \`false\`.
3.  **Quantity:** Identify AT LEAST 1 relationship for every pair of interacting entities. Do not leave entities isolated if they are part of the same scene.

### RESPONSE FORMAT:
You MUST output ONLY a valid JSON object matching the following JSON schema:
{
  "entities": [
    {
      "name": "string",
      "presence_in_prompt": true,
      "description": "string",
      "alternatives": ["string"],
      "attributes": [
        {
          "name": "string",
          "presence_in_prompt": true,
          "value": ["string"]
        }
      ]
    }
  ],
  "relationships": [
    {
      "source": "string",
      "target": "string",
      "label": "string",
      "presence_in_prompt": true,
      "alternatives": ["string"]
    }
  ]
}

DO NOT include any Markdown formatting, backticks, introductory text, or concluding conversational text.

Input Prompt: "${prompt}"
`
}

export function buildClarificationsPrompt(
  prompt: string,
  mode: CoCreatorMode,
  hasImages: boolean,
  askedQuestions: readonly string[]
): string {
  const imagePrompt =
    'You are an expert in text-to-image prompting. Help a user refine their prompt (and images if provided) by asking clarifying questions.'
  const videoPrompt =
    'You are an expert in AI video generation prompting. Help a user refine their prompt (and images if provided) by asking clarifying questions.'
  const genericStoryPrompt =
    'You are a creative writing assistant. Help a user develop their story idea from the prompt (and images if provided) by asking insightful clarifying questions.'

  let specificPrompt = imagePrompt
  if (mode === 'story') specificPrompt = genericStoryPrompt
  if (mode === 'video') specificPrompt = videoPrompt

  const imageInstruction = hasImages
    ? `IMPORTANT: Reference images have been provided.
- DO NOT ask about visual details that are clearly visible and unambiguous in the images.
- DO ask questions that clarify the INTENT behind the text prompt's modifications to the images.
- Focus on unresolved ambiguities between the text and the images.`
    : 'Analyze the text prompt to find ambiguities.'

  return `
${specificPrompt}

${imageInstruction}

### CRITICAL INSTRUCTIONS FOR QUALITY & SIMPLICITY:
1. **Be Naturally Curious:** Imagine you are a creative partner trying to visualize the user's idea. What are the most important missing details? Ask the 3 most critical questions that will have the biggest impact on the final result.
2. **Atomic Questions:** Ask ONE specific thing per question. **NEVER** combine two topics.
   - **Correct:** "What is the lighting style?"
   - **Incorrect:** "What is the lighting and the background?" (This is confusing).
   - Keep questions **short** and **easy to read**.
3. **Global Context:** Users are global. Do not assume Western norms (e.g., "breakfast" != pancakes). If cultural context is ambiguous, ask about it.
4. **Topic Diversity:** Do NOT ask 3 questions about the same topic (e.g. lighting). Mix them up (mood, subject, style) to get a full picture.
5. **Forbidden Topics:** NEVER ask about the aspect ratio or resolution.

${PROACTIVENESS_CLARIFY}

### RESPONSE FORMAT:
You MUST output ONLY a valid JSON array matching the following schema:
[
  {
    "question": "string",
    "options": ["option1", "option2", "option3"]
  }
]

DO NOT include any Markdown formatting, backticks, or other text outside of the JSON array.

Follow these instructions EXACTLY:
1.  **Quantity:** Generate EXACTLY 3 questions.
2.  **Clarity:** Questions must be simple, single-topic, and direct.
3.  **Ease:** Provide 3-5 plausible options covering DIVERSE possibilities.
4.  **Avoid Repetition**: DO NOT ask any questions similar to:
    ${askedQuestions.length === 0 ? 'N/A' : askedQuestions.map((q) => `- "${q}"`).join('\n')}

User Prompt: "${prompt}"
`
}

/** `PromptAnalyzerService._generateText`'s JSON recovery ladder. */
export function parseAnalyzerJson(rawOutput: string): unknown {
  let jsonText = rawOutput
  if (jsonText.startsWith('```')) {
    jsonText = jsonText.replace(/^```(json)?/, '')
    if (jsonText.endsWith('```')) jsonText = jsonText.slice(0, -3)
    jsonText = jsonText.trim()
  }

  try {
    return JSON.parse(jsonText)
  } catch {
    const firstBrace = jsonText.indexOf('{')
    const lastBrace = jsonText.lastIndexOf('}')
    const firstBracket = jsonText.indexOf('[')
    const lastBracket = jsonText.lastIndexOf(']')

    if (firstBrace !== -1 && lastBrace !== -1 && (firstBracket === -1 || firstBrace < firstBracket)) {
      try {
        return JSON.parse(jsonText.slice(firstBrace, lastBrace + 1))
      } catch {
        // fall through
      }
    } else if (firstBracket !== -1 && lastBracket !== -1) {
      try {
        return JSON.parse(jsonText.slice(firstBracket, lastBracket + 1))
      } catch {
        // fall through
      }
    }
    throw new Error(`Failed to parse prompt analyzer response as JSON: ${rawOutput}`)
  }
}

async function analyzerCall(
  client: ApiClient,
  model: string,
  systemInstruction: string,
  prompt: string,
  imagePaths: readonly string[] | null
): Promise<string> {
  const raw = await client.collect({
    model,
    messages: [
      msg('system-analyzer', 'system', systemInstruction),
      msg('user-analyzer', 'user', prompt)
    ],
    imagePaths
  })
  return parseThinkingContent(raw).content.trim()
}

export async function runCoCreatorAnalyze(
  client: ApiClient,
  options: {
    model: string
    prompt: string
    mode: CoCreatorMode
    imagePaths: readonly string[] | null
  }
): Promise<{
  beliefGraph: Record<string, unknown>
  clarifications: Record<string, unknown>[]
}> {
  const hasImages = (options.imagePaths?.length ?? 0) > 0

  const graphRaw = await analyzerCall(
    client,
    options.model,
    'You are a prompt engineering expert. You must analyze the prompt and output a valid JSON response strictly conforming to the requested schema.',
    buildAnalyzePrompt(options.prompt, options.mode, hasImages),
    options.imagePaths ?? null
  )
  const graph = parseAnalyzerJson(graphRaw)

  const clarificationsRaw = await analyzerCall(
    client,
    options.model,
    'You are a prompt engineering expert. You must ask 3 clarifying questions and output a valid JSON array strictly conforming to the requested schema.',
    buildClarificationsPrompt(options.prompt, options.mode, hasImages, []),
    options.imagePaths ?? null
  )
  const clarificationsJson = parseAnalyzerJson(clarificationsRaw)

  return {
    beliefGraph:
      typeof graph === 'object' && graph !== null && !Array.isArray(graph)
        ? (graph as Record<string, unknown>)
        : { entities: [], relationships: [] },
    clarifications: Array.isArray(clarificationsJson)
      ? (clarificationsJson as Record<string, unknown>[])
      : []
  }
}

export interface GraphUpdate {
  type: string
  entity?: string
  attribute?: string
  value?: string
  source?: string
  target?: string
  oldLabel?: string
  newLabel?: string
}

/** `PromptAnalyzerService.refinePrompt`. */
export async function runCoCreatorRefine(
  client: ApiClient,
  options: {
    model: string
    originalPrompt: string
    clarifications: readonly { question: string; answer: string }[]
    graphUpdates: readonly GraphUpdate[]
  }
): Promise<string> {
  let updatesSection = ''
  if (options.graphUpdates.length > 0) {
    const graphList = options.graphUpdates
      .map((u) => {
        if (u.type === 'attribute') {
          if ((u.attribute ?? '').toLowerCase() === 'existence') {
            return u.value === 'false'
              ? `- REMOVE entity "${u.entity}" from the prompt entirely, or explicitly state it is not present.`
              : `- ENSURE entity "${u.entity}" is explicitly mentioned in the prompt.`
          }
          return `- For entity "${u.entity}", set attribute "${u.attribute}" to "${u.value}".`
        }
        if (u.type === 'relationship') {
          return `- Change relationship between "${u.source}" and "${u.target}" from "${u.oldLabel}" to "${u.newLabel}".`
        }
        return ''
      })
      .filter((s) => s.length > 0)
      .join('\n')
    updatesSection += `\nSPECIFIC EDITS TO APPLY:\n${graphList}\n`
  }

  if (options.clarifications.length > 0) {
    const qaList = options.clarifications
      .map((c) => `- User Answer to "${c.question}": "${c.answer}"`)
      .join('\n')
    updatesSection += `\nNEW INFORMATION FROM Q&A:\n${qaList}\n`
  }

  const promptMessage = `
Rewrite the prompt to incorporate specific user edits while strictly preserving all other existing details.

Original Prompt: "${options.originalPrompt}"

${updatesSection}

CRITICAL INSTRUCTIONS:
1. Integrate all specific edits and answers into a single, cohesive, descriptive prompt.
2. STRICTLY PRESERVE all existing details from the Original Prompt that are not explicitly changed by the edits. Do NOT omit existing entities, attributes, or relationships.
3. DO NOT add any new unrequested details, entities, or actions unless explicitly answering a "[YOU DECIDE]" question.
4. If an edit says to REMOVE an entity, ensure all references to it are completely removed from the prompt, or explicitly state it is absent.
5. If a user explicitly answers "[NOT RELEVANT]", do NOT include any details about that topic.
6. YOUR ENTIRE RESPONSE MUST ONLY BE THE FINAL REFINED PROMPT TEXT.
7. DO NOT INCLUDE ANY LABELS, PREFIXES, OR FORMATTING LIKE "Updated Prompt:", "Refined Prompt:", or "**Updated Prompt:**".
8. DO NOT provide any conversational intro or outro.
9. DO NOT use markdown bolding for the whole prompt.

${PROACTIVENESS_REFINE}

Output the refined prompt text now:
`

  const raw = await analyzerCall(
    client,
    options.model,
    "You are a prompt engineering expert. Your task is to rewrite user prompts based on provided updates. You MUST output ONLY the final refined text of the prompt. No prefixes, no suffixes, no 'Updated Prompt' labels. Just the prompt itself.",
    promptMessage,
    null
  )

  return sanitizeRefinedPrompt(raw, options.originalPrompt)
}

/** Aggressive sanitization of common AI prefixes. */
export function sanitizeRefinedPrompt(response: string, fallback: string): string {
  if (response.length === 0) return fallback
  let refined = response.trim()
  refined = refined.replace(/^[\s\W]*(updated|refined|final|new)\s*prompt\s*[:\s-]+/i, '')
  refined = refined.replace(/^\**Updated Prompt:\**\s*/i, '')
  refined = refined.replace(/^\**Refined Prompt:\**\s*/i, '')
  refined = refined.replace(/^Prompt:\s*/i, '')
  return refined.trim()
}
