<!-- The settings most people leave alone, behind "more settings". -->
<script lang="ts">
  import type { TrainerStatus, TrainSettings } from './api'
  import { t } from './i18n/index.svelte'
  import { SCHEDULERS, TIMESTEPS } from './trainSettings'

  let { settings, trainer }: { settings: TrainSettings; trainer: TrainerStatus | null } = $props()

  const anima = $derived(settings.architecture === 'anima')

  /** Steps and CFG are the same for every preview prompt; the first one shows them. */
  function setSampling(field: 'steps' | 'cfg_scale', value: number) {
    if (!Number.isFinite(value) || value <= 0) return
    for (const p of settings.sample_prompts) p[field] = value
  }

  function chooseTimesteps(mode: TrainSettings['timestep_sampling']) {
    settings.timestep_sampling = mode
    // A shift of 1 moves nothing: start from a value that does.
    if (mode === 'shift' && settings.discrete_flow_shift === 1) settings.discrete_flow_shift = 3
  }

  const nullable = (value: string) => (value.trim() === '' ? null : Number(value))
</script>

<details>
  <summary>{t().setup.more}</summary>
  <div class="fields">
    <label><span>{t().setup.lr}</span><input class="input input-sm" type="number" step="0.00001" bind:value={settings.unet_lr} /></label>
    <label>
      <span>{t().setup.optimizer}</span>
      <select class="select select-sm" bind:value={settings.optimizer}>
        <option value="adamw">AdamW</option>
        <option value="prodigy">{t().setup.prodigy}</option>
      </select>
    </label>
    <label>
      <span>{t().setup.scheduler}</span>
      <select class="select select-sm" bind:value={settings.lr_scheduler}>
        {#each SCHEDULERS as s (s)}<option value={s}>{t().setup.schedulers[s]}</option>{/each}
      </select>
    </label>
    <label><span>{t().setup.warmup}</span><input class="input input-sm" type="number" min="0" bind:value={settings.lr_warmup_steps} /></label>
    <label><span>{t().setup.rank}</span><input class="input input-sm" type="number" min="1" max="256" bind:value={settings.network_dim} /></label>
    <label><span>{t().setup.alpha}</span><input class="input input-sm" type="number" min="0" step="0.5" bind:value={settings.network_alpha} /></label>
    <label><span>{t().setup.batchSize}</span><input class="input input-sm" type="number" min="1" max="8" bind:value={settings.batch_size} /></label>
    <label><span>{t().setup.repeats}</span><input class="input input-sm" type="number" min="1" max="100" bind:value={settings.repeats} /></label>
    <label>
      <span>{t().setup.resolution}</span>
      <select class="select select-sm" bind:value={settings.resolution}>
        <option value={768}>768</option>
        <option value={1024}>1024</option>
      </select>
    </label>
    <label>
      <span>{t().setup.sampleSteps}</span>
      <input class="input input-sm"
        type="number"
        min="1"
        max="150"
        value={settings.sample_prompts[0]?.steps ?? ''}
        onchange={(e) => setSampling('steps', Number(e.currentTarget.value))}
      />
    </label>
    <label>
      <span>{t().setup.sampleCfg}</span>
      <input class="input input-sm"
        type="number"
        min="1"
        step="0.5"
        value={settings.sample_prompts[0]?.cfg_scale ?? ''}
        onchange={(e) => setSampling('cfg_scale', Number(e.currentTarget.value))}
      />
    </label>
    {#if !anima}
    <label>
      <span>{t().setup.minSnr}</span>
      <input class="input input-sm"
        type="number"
        min="0"
        placeholder={t().setup.off}
        value={settings.min_snr_gamma ?? ''}
        onchange={(e) => (settings.min_snr_gamma = nullable(e.currentTarget.value))}
      />
    </label>
    <label>
      <span>{t().setup.noiseOffset}</span>
      <input class="input input-sm"
        type="number"
        min="0"
        step="0.01"
        placeholder={t().setup.off}
        value={settings.noise_offset ?? ''}
        onchange={(e) => (settings.noise_offset = nullable(e.currentTarget.value))}
      />
    </label>
    {:else}
    <label>
      <span>{t().setup.timesteps}</span>
      <select class="select select-sm"
        value={settings.timestep_sampling}
        onchange={(e) => chooseTimesteps(e.currentTarget.value as TrainSettings['timestep_sampling'])}
      >
        {#each TIMESTEPS as mode (mode)}<option value={mode}>{t().setup.timestepModes[mode]}</option>{/each}
      </select>
    </label>
    {#if settings.timestep_sampling === 'sigmoid'}
      <label><span>{t().setup.sigmoidScale}</span><input class="input input-sm" type="number" min="0.1" step="0.1" bind:value={settings.sigmoid_scale} /></label>
    {:else if settings.timestep_sampling === 'shift'}
      <label><span>{t().setup.flowShift}</span><input class="input input-sm" type="number" min="1" step="0.5" bind:value={settings.discrete_flow_shift} /></label>
    {/if}
    {/if}
    <label><span>{t().setup.seed}</span><input class="input input-sm" type="number" bind:value={settings.seed} /></label>
    <label>
      <span>{t().setup.keepTokens}</span>
      <input class="input input-sm" type="number" min="0" bind:value={settings.keep_tokens} />
    </label>
    <label>
      <span>{t().setup.captionDropout}</span>
      <input class="input input-sm" type="number" min="0" max="1" step="0.05" bind:value={settings.caption_dropout_rate} />
    </label>
    <label>
      <span>{t().setup.precision}</span>
      <select class="select select-sm" bind:value={settings.mixed_precision} disabled={trainer?.device === 'mps'}>
        {#if trainer?.device === 'mps'}
          <option value="no">{t().setup.precisionMac}</option>
        {:else}
          <option value="fp16">{t().setup.precisionFp16}</option>
          <option value="bf16">bf16</option>
          <option value="no">{t().setup.precisionFull}</option>
        {/if}
      </select>
    </label>
    <label><span>{t().setup.outputName}</span><input class="input input-sm" type="text" bind:value={settings.output_name} /></label>
    <label class="check"><input class="checkbox checkbox-sm" type="checkbox" bind:checked={settings.shuffle_caption} /><span>{t().setup.shuffle}</span></label>
    {#if !anima}
    <label class="check">
      <input class="checkbox checkbox-sm" type="checkbox" bind:checked={settings.train_text_encoder} /><span>{t().setup.trainTextEncoder}</span>
    </label>
    {/if}
    {#if settings.train_text_encoder && !anima}
      <label>
        <span>{t().setup.textEncoderLr}</span>
        <input class="input input-sm" type="number" step="0.00001" bind:value={settings.text_encoder_lr} />
      </label>
    {/if}
  </div>
</details>

<style>
  /* The form lays out its own children only: this one takes the same width as its siblings. */
  details {
    max-width: 640px;
    width: 100%;
  }
  details summary {
    cursor: pointer;
    color: var(--text-2);
    width: fit-content;
  }
  .fields {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: var(--space-2) var(--space-5);
    margin-top: var(--space-3);
  }
  .fields label {
    display: grid;
    grid-template-columns: 1fr 150px;
    align-items: center;
    gap: var(--space-2);
  }
  .fields label span {
    color: var(--text-2);
  }
  .fields label.check {
    grid-template-columns: auto 1fr;
  }
</style>
