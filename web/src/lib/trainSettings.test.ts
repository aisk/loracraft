import { describe, expect, it } from 'vitest'
import type { BaseModel, TrainSettings } from './api'
import { FAMILY_DEFAULTS, SAMPLING, samplingFor, switchModel } from './trainSettings'

const model = (path: string, architecture: BaseModel['architecture'], extra: Partial<BaseModel> = {}): BaseModel => ({
  path,
  name: path,
  size_gb: 6,
  architecture,
  v_prediction: false,
  zero_terminal_snr: false,
  ...extra,
})

// A form as the server's draft opens it (see drafts.py).
const draft = (): TrainSettings => ({
  architecture: 'sdxl',
  base_model: '',
  text_encoder: null,
  vae: null,
  prediction_type: 'epsilon',
  zero_terminal_snr: false,
  output_name: 'hero',
  resolution: 1024,
  repeats: 8,
  shuffle_caption: true,
  keep_tokens: 1,
  caption_dropout_rate: 0,
  network_dim: 16,
  network_alpha: 8,
  epochs: 10,
  batch_size: 1,
  optimizer: 'adamw',
  unet_lr: 1e-4,
  train_text_encoder: false,
  text_encoder_lr: 5e-5,
  lr_scheduler: 'cosine',
  lr_warmup_steps: 0,
  ...FAMILY_DEFAULTS.sdxl,
  ...FAMILY_DEFAULTS.anima,
  mixed_precision: 'fp16',
  seed: 42,
  save_every_n_epochs: 1,
  sample_every_n_epochs: 1,
  sample_prompts: [0, 1].map((i) => ({
    prompt: 'tok, solo',
    negative_prompt: SAMPLING.sdxl.negative,
    width: 832,
    height: 1216,
    steps: SAMPLING.sdxl.steps,
    cfg_scale: SAMPLING.sdxl.cfg_scale,
    seed: 1000 + i,
  })),
})

describe('samplingFor', () => {
  it('tells turbo Anima models by their file name', () => {
    expect(samplingFor('sdxl', '/models/turbo-xl.safetensors')).toBe('sdxl')
    expect(samplingFor(undefined, '/models/a.safetensors')).toBe('sdxl')
    expect(samplingFor('anima', '/models/anima-preview.safetensors')).toBe('anima')
    expect(samplingFor('anima', 'C:\\models\\Anima-Turbo.safetensors')).toBe('animaTurbo')
    // Only the file's own name counts, not the folder it is in.
    expect(samplingFor('anima', '/turbo/anima-preview.safetensors')).toBe('anima')
  })
})

describe('switchModel', () => {
  it('resets SDXL-only settings and swaps preview defaults when moving to Anima', () => {
    const settings = draft()
    switchModel(settings, '/sdxl.safetensors', model('/sdxl.safetensors', 'sdxl', { v_prediction: true, zero_terminal_snr: true }))
    expect(settings.prediction_type).toBe('v_prediction')
    expect(settings.zero_terminal_snr).toBe(true)
    settings.min_snr_gamma = 1
    settings.noise_offset = 0.05
    settings.timestep_sampling = 'uniform'
    settings.train_text_encoder = true
    settings.sample_prompts[1].negative_prompt = 'my own negative'

    switchModel(settings, '/anima.safetensors', model('/anima.safetensors', 'anima'))
    expect(settings.architecture).toBe('anima')
    expect(settings.base_model).toBe('/anima.safetensors')
    expect(settings).toMatchObject(FAMILY_DEFAULTS.anima)
    // The SDXL fields are not Anima's, so they stay as they were.
    expect(settings.min_snr_gamma).toBe(1)
    expect(settings.prediction_type).toBe('epsilon')
    expect(settings.zero_terminal_snr).toBe(false)
    expect(settings.train_text_encoder).toBe(false)
    expect(settings.sample_prompts[0]).toMatchObject({
      steps: SAMPLING.anima.steps,
      cfg_scale: SAMPLING.anima.cfg_scale,
      negative_prompt: SAMPLING.anima.negative,
    })
    expect(settings.sample_prompts[1].negative_prompt).toBe('my own negative')
  })

  it('restores the SDXL loss settings when moving back from Anima', () => {
    const settings = draft()
    switchModel(settings, '/anima.safetensors', model('/anima.safetensors', 'anima'))
    settings.min_snr_gamma = null
    settings.text_encoder = '/qwen.safetensors'
    settings.vae = '/vae.safetensors'

    switchModel(settings, '/sdxl.safetensors', model('/sdxl.safetensors', 'sdxl'))
    expect(settings.architecture).toBe('sdxl')
    expect(settings.min_snr_gamma).toBe(5)
    expect(settings.noise_offset).toBeNull()
    expect(settings.text_encoder).toBeNull()
    expect(settings.vae).toBeNull()
    expect(settings.sample_prompts[0]).toMatchObject({ steps: SAMPLING.sdxl.steps, negative_prompt: SAMPLING.sdxl.negative })
  })

  it('switches previews between Anima and its turbo model', () => {
    const settings = draft()
    switchModel(settings, '/anima.safetensors', model('/anima.safetensors', 'anima'))
    switchModel(settings, '/anima-turbo.safetensors', model('/anima-turbo.safetensors', 'anima'))
    expect(settings.sample_prompts[0]).toMatchObject({ steps: 8, cfg_scale: 1, negative_prompt: SAMPLING.animaTurbo.negative })
  })

  it('only records the path of a model it does not know', () => {
    const settings = draft()
    const before = structuredClone(settings)
    switchModel(settings, '/gone.safetensors', undefined)
    expect(settings).toEqual({ ...before, base_model: '/gone.safetensors' })
  })
})
