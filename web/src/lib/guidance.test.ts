import { describe, expect, it } from 'vitest'
import type { DatasetImage, Project } from './api'
import { constantTags, countAdvice } from './guidance'

const project = (kind: Project['kind']): Project => ({ id: 1, name: 'p', kind, trigger: 'tok', notes: '', created_at: '' })
const images = (captions: string[]): DatasetImage[] =>
  captions.map((caption, id) => ({ id, project_id: 1, filename: `${id}.png`, width: 1024, height: 1024, caption }))

describe('countAdvice', () => {
  it('flags too few images for the kind of LoRA', () => {
    expect(countAdvice('character', 10).ok).toBe(false)
    expect(countAdvice('character', 20).ok).toBe(true)
    expect(countAdvice('style', 20).ok).toBe(false)
  })
})

describe('constantTags', () => {
  const captions = Array.from({ length: 10 }, (_, i) => `tok, 1girl, masterpiece, red hair, pose ${i}`)

  it('lists tags on nearly every image, leaving out the trigger, quality and count tags', () => {
    expect(constantTags(project('character'), images(captions))).toEqual(['red hair'])
  })

  it('counts count tags for a style, where who is in the picture should vary', () => {
    expect(constantTags(project('style'), images(captions))).toEqual(['1girl', 'red hair'])
  })

  it('says nothing about a handful of captions', () => {
    expect(constantTags(project('character'), images(captions.slice(0, 5)))).toEqual([])
  })
})
