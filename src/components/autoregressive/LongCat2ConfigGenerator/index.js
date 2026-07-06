import React from 'react';
import ConfigGenerator from '../../base/ConfigGenerator';

/**
 * LongCat-2.0 Configuration Generator
 * Supports meituan-longcat/LongCat-2.0-FP8 deployment.
 */
const LongCat2ConfigGenerator = () => {
  const config = {
    modelId: 'meituan-longcat/LongCat-2.0-FP8',

    options: {
      deployment: {
        name: 'deployment',
        title: 'Deployment',
        items: [
          { id: 'b300_8gpu', label: '8x B300', subtitle: 'Validated', default: true },
          { id: 'h20_16gpu', label: '16x H20', subtitle: 'Model card', default: false },
        ]
      },
      multithreadLoad: {
        name: 'multithreadLoad',
        title: 'Weight Loading',
        items: [
          { id: 'enabled', label: 'Multithread', default: true },
          { id: 'disabled', label: 'Default', default: false },
        ]
      }
    },

    generateCommand: function(values) {
      const isH20 = values.deployment === 'h20_16gpu';
      const tp = isH20 ? 16 : 8;
      const ep = isH20 ? 16 : 8;

      let cmd = 'python3 -m sglang.launch_server \\\n';
      cmd += `  --model-path ${this.modelId} \\\n`;
      cmd += '  --trust-remote-code \\\n';
      cmd += '  --host 0.0.0.0 \\\n';
      cmd += '  --port 13423 \\\n';
      cmd += `  --tp ${tp} \\\n`;
      cmd += `  --ep ${ep} \\\n`;
      cmd += '  --max-running-requests 64 \\\n';
      cmd += '  --mem-fraction-static 0.92 \\\n';
      cmd += '  --chunked-prefill-size 2048 \\\n';
      cmd += '  --nsa-prefill-backend fa3 \\\n';
      cmd += '  --kv-cache-dtype bfloat16 \\\n';

      if (values.multithreadLoad === 'enabled') {
        cmd += '  --model-loader-extra-config \'{\"enable_multithread_load\":true,\"num_threads\":12}\' \\\n';
      }

      if (isH20) {
        cmd += '  --nnodes 2 \\\n';
        cmd += '  --node-rank <node-rank> \\\n';
        cmd += '  --dist-init-addr <rank0-host>:20000 \\\n';
      }

      cmd = cmd.trimEnd();
      if (cmd.endsWith('\\')) {
        cmd = cmd.slice(0, -1).trimEnd();
      }

      return cmd;
    }
  };

  return <ConfigGenerator config={config} />;
};

export default LongCat2ConfigGenerator;
