import { describe, expect, it } from 'vitest'
import {
  IPC,
  localEnhancerLmStudioSwitchSchema,
  localEnhancerLoadSchema,
  localEnhancerModelActionSchema,
  localEnhancerModelIdSchema,
  localEnhancerOwnFileStateSchema,
  localEnhancerOwnFolderActionSchema
} from '../../src/shared/ipc'
import { configPatchSchema } from '../../src/shared/ipc/config'
import { localEnhancerModelId, localEnhancerModelIdOrDefault } from '../../src/shared/local-enhancer'

/**
 * what the own files' channels take from the renderer — a folder id MAIN listed, a boolean, or nothing;
 * never a path, a URL or an argument — and how a model id reads: an own file's `own:<16 hex>` is taken by a load and
 * the choice, refused by every download, cancel and delete, and never read as the default.
 */

const OWN = 'own:0123456789abcdef'
const PATHS = [
  'C:\\Users\\someone\\models\\x.gguf',
  'D:/models/x.gguf',
  '\\\\server\\share\\x.gguf',
  '../x.gguf',
  'file:///C:/x.gguf',
  'https://huggingface.co/x/resolve/main/x.gguf',
  'own:0123456789ABCDEF',
  'own:0123456789abcde',
  'own:0123456789abcdef0',
  'own:../0123456789ab',
  '--mmproj'
]

describe('the own files’ channels', () => {
  it('exist in the Local Enhancer’s domain', () => {
    expect([
      IPC.localEnhancerRefreshOwnFiles,
      IPC.localEnhancerAddOwnFolder,
      IPC.localEnhancerRemoveOwnFolder,
      IPC.localEnhancerOpenOwnFolder,
      IPC.localEnhancerSetLmStudioFiles
    ]).toEqual([
      'localEnhancer:refreshOwnFiles',
      'localEnhancer:addOwnFolder',
      'localEnhancer:removeOwnFolder',
      'localEnhancer:openOwnFolder',
      'localEnhancer:setLmStudioFiles'
    ])
  })

  it('take a folder id or a boolean, and nothing else', () => {
    expect(Object.keys(localEnhancerOwnFolderActionSchema.shape)).toEqual(['folderId'])
    expect(Object.keys(localEnhancerLmStudioSwitchSchema.shape)).toEqual(['on'])
    expect(localEnhancerOwnFolderActionSchema.safeParse({ folderId: '0123456789abcdef' }).success).toBe(true)
    for (const folderId of [...PATHS, 'C:\\', '0123456789ABCDEF', '0123456789abcdef0', '']) {
      expect(localEnhancerOwnFolderActionSchema.safeParse({ folderId }).success).toBe(false)
    }
    // An extra field is dropped, never carried through.
    expect(localEnhancerOwnFolderActionSchema.parse({ folderId: '0123456789abcdef', path: 'C:\\x' })).toEqual({ folderId: '0123456789abcdef' })
    expect(localEnhancerLmStudioSwitchSchema.safeParse({ on: true }).success).toBe(true)
    for (const on of ['true', 1, 'C:\\x', null]) expect(localEnhancerLmStudioSwitchSchema.safeParse({ on }).success).toBe(false)
  })

  it('name no file’s place in the list they answer', () => {
    const keys = Object.keys(localEnhancerOwnFileStateSchema.shape)
    expect(keys).not.toContain('path')
    expect(keys).not.toContain('where')
    expect(keys).not.toContain('modelPath')
    expect(keys).not.toContain('projectorPath')
  })
})

describe('a model id on the bridge', () => {
  it('is a catalogue id or an own file’s id for a load and for the choice', () => {
    for (const modelId of ['gemma4_e4b', 'qwen35_4b_abliterated', OWN]) {
      expect(localEnhancerLoadSchema.safeParse({ modelId }).success).toBe(true)
      expect(configPatchSchema.safeParse({ localEnhancer: { modelId } }).success).toBe(true)
    }
    for (const modelId of PATHS) {
      expect(localEnhancerModelIdSchema.safeParse(modelId).success).toBe(false)
      expect(localEnhancerLoadSchema.safeParse({ modelId }).success).toBe(false)
      expect(configPatchSchema.safeParse({ localEnhancer: { modelId } }).success).toBe(false)
    }
  })

  it('is a catalogue id alone for a download, a cancel and a delete', () => {
    expect(localEnhancerModelActionSchema.safeParse({ modelId: 'gemma4_e4b' }).success).toBe(true)
    expect(localEnhancerModelActionSchema.safeParse({ modelId: OWN }).success).toBe(false)
  })

  it('reads an own file’s id as itself, listed or not, and never as the default', () => {
    expect(localEnhancerModelId([OWN], ['gemma4_e4b'])).toBe(OWN)
    expect(localEnhancerModelIdOrDefault([OWN], [])).toBe(OWN)
    // Any other id the list does not hold reads as the default, as before.
    expect(localEnhancerModelIdOrDefault(['gone_model'], ['gemma4_e4b'])).toBe('gemma4_e4b')
    expect(localEnhancerModelIdOrDefault(['own:XYZ'], ['gemma4_e4b'])).toBe('gemma4_e4b')
    expect(localEnhancerModelIdOrDefault(['wan2gp-3'], [])).toBe('qwen35_4b_abliterated')
  })
})
