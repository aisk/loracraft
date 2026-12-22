<!-- This Python environment cannot use the GPU: why, and the command that fixes it. -->
<script lang="ts">
  import type { TrainerStatus } from './api'
  import { around, t } from './i18n/index.svelte'

  let { trainer }: { trainer: TrainerStatus } = $props()

  const help = $derived(around(t().setup.torchHelp))
</script>

<div class="notice">
  {#if trainer.problem === 'missing'}
    <p>{t().setup.torchMissing}</p>
  {:else if trainer.problem === 'no_gpu'}
    <p>{t().setup.torchNoGpu(trainer.torch_version)}</p>
  {:else}
    <p>{t().setup.torchBroken}</p>
  {/if}
  <p class="help">
    {help[0]}<a class="link" href="https://pytorch.org/get-started/locally/" target="_blank" rel="noreferrer">pytorch.org</a>{help[1]}
  </p>
  <code>
    "{trainer.python}" -m pip install torch --index-url &lt;{t().setup.installSource}&gt;{trainer.problem === 'missing' ? '' : ' --force-reinstall'}
  </code>
</div>

<style>
  .notice {
    display: flex;
    flex-direction: column;
    gap: var(--space-2);
    padding: var(--space-3) var(--space-4);
    border-radius: var(--radius-lg);
    background: var(--accent-bg);
  }
  p {
    margin: 0;
  }
  .help {
    color: var(--text-2);
    line-height: 1.6;
  }
  code {
    font-family: var(--font-mono);
    font-size: var(--text-sm);
    overflow-wrap: anywhere;
    user-select: all;
  }
</style>
