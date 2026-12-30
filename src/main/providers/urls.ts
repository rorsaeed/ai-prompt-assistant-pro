

/**
 * Base-URL normalization. trailing slashes are stripped to
 * avoid the 301 redirects Ollama and LM Studio issue. Preserve exactly.
 */
export function stripTrailingSlashes(url: string): string {
  let value = url.trim()
  while (value.endsWith('/')) value = value.slice(0, -1)
  return value
}

/** `APIClient._openAICompatBaseUrl`. */
export function openAiCompatBaseUrl(baseUrl: string): string {
  const normalized = stripTrailingSlashes(baseUrl)
  return normalized.endsWith('/v1') ? normalized : `${normalized}/v1`
}

/**
 * True when the base URL points at Vertex AI rather than the Gemini Developer
 * API.
 */
export function isVertexEndpoint(baseUrl: string): boolean {
  return stripTrailingSlashes(baseUrl).includes('aiplatform.googleapis.com')
}

/** `APIClient._googleContentUrl`. */
export function googleContentUrl(
  baseUrl: string,
  model: string,
  method: string,
  apiKey: string
): string {
  const base = stripTrailingSlashes(baseUrl)
  const params = `?key=${apiKey}&alt=sse`
  if (isVertexEndpoint(base)) {
    return `${base}/v1/publishers/google/models/${model}:${method}${params}`
  }
  return `${base}/v1beta/models/${model}:${method}${params}`
}

/** `APIClient._vertexContentUrl`. */
export function vertexContentUrl(
  baseUrl: string,
  model: string,
  method: string,
  apiKey: string
): string {
  const base = stripTrailingSlashes(baseUrl)
  const isOAuth = apiKey.startsWith('ya29.') || apiKey.length > 100
  const params = isOAuth ? '?alt=sse' : `?key=${apiKey}&alt=sse`
  if (base.includes('/projects/')) {
    return `${base}/publishers/google/models/${model}:${method}${params}`
  }
  return `${base}/v1/publishers/google/models/${model}:${method}${params}`
}

/** Vertex auth style: OAuth bearer for `ya29.`/long tokens, API key otherwise. */
export function vertexIsOAuth(apiKey: string): boolean {
  return apiKey.startsWith('ya29.') || apiKey.length > 100
}
