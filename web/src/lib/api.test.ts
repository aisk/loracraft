import { beforeEach, describe, expect, it } from 'vitest'
import { checkpointEpoch, formatDuration, parseSampleName, splitTags, uploadParts } from './api'
import { setLocale } from './i18n/index.svelte'

beforeEach(() => setLocale('en'))

describe('splitTags', () => {
  it('trims tags and drops empty ones', () => {
    expect(splitTags(' tok, red hair ,, blue eyes,')).toEqual(['tok', 'red hair', 'blue eyes'])
    expect(splitTags('')).toEqual([])
  })
})

describe('uploadParts', () => {
  it('keeps every request small, and a caption with its image', () => {
    const names = ['a.png', 'b.png', 'c.png', 'a.txt', 'b.txt', 'c.txt']
    const parts = uploadParts(names.map((name) => new File([], name)), 3)
    expect(parts.map((part) => part.map((file) => file.name))).toEqual([['a.png', 'a.txt'], ['b.png', 'b.txt'], ['c.png', 'c.txt']])
    expect(uploadParts([])).toEqual([])
  })
})

describe('file names', () => {
  it('reads the epoch and prompt of a preview', () => {
    expect(parseSampleName('e003_p01.png')).toEqual({ epoch: 3, prompt: 1 })
    expect(parseSampleName('cover.png')).toBeNull()
  })

  it('reads the epoch of a checkpoint', () => {
    expect(checkpointEpoch('my-lora-000004.safetensors')).toBe(4)
    expect(checkpointEpoch('my-lora.safetensors')).toBe(0)
  })
})

describe('formatDuration', () => {
  it('picks the unit by size', () => {
    expect(formatDuration(42.4)).toBe('42 s')
    expect(formatDuration(600)).toBe('10 min')
    expect(formatDuration(3 * 3600 + 5 * 60)).toBe('3 h 5 min')
  })

  it('shows a dash for what cannot be a duration', () => {
    expect(formatDuration(-1)).toBe('—')
    expect(formatDuration(Infinity)).toBe('—')
  })
})
