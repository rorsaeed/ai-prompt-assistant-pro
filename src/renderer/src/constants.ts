/** Strings are copied byte-for-byte. */

// Caption types for system prompt builder
export const captionTypeMap: Record<string, string> = {
  Descriptive: 'Write a descriptive caption for this image in a formal tone.',
  'Descriptive (Casual)': 'Write a descriptive caption for this image in a casual tone.',
  Straightforward: 'Write a straightforward caption for this image.',
  'Stable Diffusion Prompt': 'Write a stable diffusion prompt for this image.',
  MidJourney: 'Write a MidJourney prompt for this image.',
  'Danbooru tag list': 'Write a Danbooru tag list for this image.',
  'e621 tag list': 'Write an e621 tag list for this image.',
  'Rule34 tag list': 'Write a Rule34 tag list for this image.',
  'Booru-like tag list': 'Write a Booru-like tag list for this image.',
  'Art Critic':
    'Analyze this image like an art critic would with information about its composition, style, symbolism, the use of color, light, any artistic movement it might belong to, etc.',
  'Product Listing': 'Write a product listing for this image.',
  'Social Media Post': 'Write a social media post for this image.'
}

// Caption length options
export const captionLengthMap: Record<string, string> = {
  Any: '',
  'Very Short': 'The caption should be very short (20-40 words).',
  Short: 'The caption should be short (40-60 words).',
  Medium: 'The caption should be medium length (60-120 words).',
  Long: 'The caption should be long (120-200 words).',
  'Very Long': 'The caption should be very long (200+ words).',
  '20 words': 'The caption should be approximately 20 words.',
  '30 words': 'The caption should be approximately 30 words.',
  '40 words': 'The caption should be approximately 40 words.',
  '50 words': 'The caption should be approximately 50 words.',
  '60 words': 'The caption should be approximately 60 words.',
  '70 words': 'The caption should be approximately 70 words.',
  '80 words': 'The caption should be approximately 80 words.',
  '90 words': 'The caption should be approximately 90 words.',
  '100 words': 'The caption should be approximately 100 words.',
  '110 words': 'The caption should be approximately 110 words.',
  '120 words': 'The caption should be approximately 120 words.',
  '130 words': 'The caption should be approximately 130 words.',
  '140 words': 'The caption should be approximately 140 words.',
  '150 words': 'The caption should be approximately 150 words.',
  '160 words': 'The caption should be approximately 160 words.',
  '170 words': 'The caption should be approximately 170 words.',
  '180 words': 'The caption should be approximately 180 words.',
  '190 words': 'The caption should be approximately 190 words.',
  '200 words': 'The caption should be approximately 200 words.',
  '210 words': 'The caption should be approximately 210 words.',
  '220 words': 'The caption should be approximately 220 words.',
  '230 words': 'The caption should be approximately 230 words.',
  '240 words': 'The caption should be approximately 240 words.',
  '250 words': 'The caption should be approximately 250 words.',
  '260 words': 'The caption should be approximately 260 words.'
}

// Extra options for system prompt builder
export const extraOptionsMap: Record<string, string> = {
  NAME_OPTION:
    'If there is a person/character in the image you must refer to them as {name}.',
  NO_ETHNICITY: "Don't include information about people's skin color or ethnicity.",
  NO_GENDER: "Don't include information about people's gender.",
  LIGHTING: 'Include information about lighting.',
  CAMERA_ANGLE: 'Include information about camera angle.',
  WATERMARK: 'Mention if there is a watermark.',
  JPEG_ARTIFACTS: 'Mention if there are JPEG artifacts.',
  CAMERA_DETAILS:
    'Include information about what camera was likely used and camera settings.',
  PG_CONTENT: 'If the prompt is not PG, create a safe for work version.',
  NO_RESOLUTION: "Don't include information about image resolution or image size.",
  AESTHETIC_QUALITY: 'Include information about the aesthetic quality of the image.',
  COMPOSITION_STYLE: 'Include information about the composition style of the image.',
  NO_TEXT: "Don't include information about any text in the image.",
  DEPTH_OF_FIELD: 'Include information about the depth of field of the image.',
  LIGHTING_SOURCES: 'Include information about the lighting sources in the image.',
  NO_AMBIGUITY:
    "Don't be ambiguous. For example, instead of referring to 'the person' you should specify 'the woman' or 'the man'.",
  SFW_NSFW: 'Classify the image as safe for work (SFW) or not safe for work (NSFW).',
  IMPORTANT_ELEMENTS: 'Only include the most important elements of the image.',
  NO_ARTIST: "Don't include information about the artist.",
  IMAGE_ORIENTATION:
    'Include information about the orientation and aspect ratio of the image (landscape, portrait, square).',
  VULGAR_SLANG: "It's ok to use vulgar slang if appropriate.",
  AGE_INFO: 'Include information about the age/ages of people in the image.',
  SHOT_TYPE:
    'Include information about the shot type (close up, medium shot, wide shot, etc.).',
  NO_MOOD: "Don't include information about the mood or emotion in the image.",
  VANTAGE_HEIGHT:
    'Include information about the vantage point and height (overhead, eye level, low angle, etc.).',
  WATERMARK_MENTION: 'You MUST mention if there is a watermark. Never fail to do so.',
  NO_META_PHRASES:
    "Don't use phrases like 'the image depicts', 'the image shows', 'in the image', etc. Just describe the image directly."
}

// List of extra option keys for UI checkboxes
export const extraOptionsKeys: readonly string[] = [
  'NAME_OPTION',
  'NO_ETHNICITY',
  'NO_GENDER',
  'LIGHTING',
  'CAMERA_ANGLE',
  'WATERMARK',
  'JPEG_ARTIFACTS',
  'CAMERA_DETAILS',
  'PG_CONTENT',
  'NO_RESOLUTION',
  'AESTHETIC_QUALITY',
  'COMPOSITION_STYLE',
  'NO_TEXT',
  'DEPTH_OF_FIELD',
  'LIGHTING_SOURCES',
  'NO_AMBIGUITY',
  'SFW_NSFW',
  'IMPORTANT_ELEMENTS',
  'NO_ARTIST',
  'IMAGE_ORIENTATION',
  'VULGAR_SLANG',
  'AGE_INFO',
  'SHOT_TYPE',
  'NO_MOOD',
  'VANTAGE_HEIGHT',
  'WATERMARK_MENTION',
  'NO_META_PHRASES'
]

// User-friendly labels for extra options
export const extraOptionsLabels: Record<string, string> = {
  NAME_OPTION: 'Use specific name for people',
  NO_ETHNICITY: 'Exclude ethnicity information',
  NO_GENDER: 'Exclude gender information',
  LIGHTING: 'Include lighting info',
  CAMERA_ANGLE: 'Include camera angle',
  WATERMARK: 'Mention watermarks',
  JPEG_ARTIFACTS: 'Mention JPEG artifacts',
  CAMERA_DETAILS: 'Include camera details',
  PG_CONTENT: 'Make work-safe version',
  NO_RESOLUTION: 'Exclude resolution info',
  AESTHETIC_QUALITY: 'Include aesthetic quality',
  COMPOSITION_STYLE: 'Include composition style',
  NO_TEXT: 'Exclude text in image',
  DEPTH_OF_FIELD: 'Include depth of field',
  LIGHTING_SOURCES: 'Include lighting sources',
  NO_AMBIGUITY: 'Be specific, avoid ambiguity',
  SFW_NSFW: 'Classify SFW/NSFW',
  IMPORTANT_ELEMENTS: 'Only important elements',
  NO_ARTIST: 'Exclude artist information',
  IMAGE_ORIENTATION: 'Include orientation/aspect ratio',
  VULGAR_SLANG: 'Allow vulgar slang',
  AGE_INFO: 'Include age information',
  SHOT_TYPE: 'Include shot type',
  NO_MOOD: 'Exclude mood/emotion',
  VANTAGE_HEIGHT: 'Include vantage point/height',
  WATERMARK_MENTION: 'Always mention watermarks',
  NO_META_PHRASES: 'Avoid meta phrases'
}
