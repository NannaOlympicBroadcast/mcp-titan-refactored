import * as tf from '@tensorflow/tfjs-node';
import * as fs from 'fs/promises';
import * as path from 'path';
import { BinaryStorage } from '../persistence/BinaryStorage.js';
import { IMemoryState } from '../types.js';

async function runBenchmark() {
    console.log('🚀 Starting Storage Benchmark...');

    // Configuration
    const NUM_SLOTS = 10000;
    const DIMENSION = 384;

    console.log(`Generating mock data: ${NUM_SLOTS} slots x ${DIMENSION} dimensions...`);

    // Create mock state
    const state: IMemoryState = tf.tidy(() => {
        return {
            shortTerm: tf.randomNormal([NUM_SLOTS, DIMENSION]),
            longTerm: tf.randomNormal([NUM_SLOTS, DIMENSION]),
            meta: tf.randomNormal([NUM_SLOTS, 64]), // Smaller meta dimension
            timestamps: tf.randomUniform([NUM_SLOTS]),
            accessCounts: tf.randomUniform([NUM_SLOTS], 0, 100, 'int32'),
            surpriseHistory: tf.randomUniform([NUM_SLOTS])
        };
    });

    // Ensure data is ready
    await state.shortTerm.data();

    const jsonPath = path.join(__dirname, 'benchmark_temp.json');
    const binPath = path.join(__dirname, 'benchmark_temp.bin');

    const results = {
        json: { write: 0, read: 0, size: 0 },
        proto: { write: 0, read: 0, size: 0 }
    };

    try {
        // --- JSON Benchmark ---
        console.log('\nTesting JSON Storage (Legacy)...');

        // Write JSON
        const startJsonWrite = performance.now();
        const jsonPayload = {
            shortTerm: await state.shortTerm.array(),
            longTerm: await state.longTerm.array(),
            meta: await state.meta.array(),
            timestamps: await state.timestamps.array(),
            accessCounts: await state.accessCounts.array(),
            surpriseHistory: await state.surpriseHistory.array()
        };
        await fs.writeFile(jsonPath, JSON.stringify(jsonPayload));
        results.json.write = performance.now() - startJsonWrite;

        // Size JSON
        const jsonStats = await fs.stat(jsonPath);
        results.json.size = jsonStats.size / (1024 * 1024); // MB

        // Read JSON
        const startJsonRead = performance.now();
        const jsonData = JSON.parse(await fs.readFile(jsonPath, 'utf-8'));
        // Simulate tensor reconstruction cost
        tf.tidy(() => {
            tf.tensor(jsonData.shortTerm);
            tf.tensor(jsonData.longTerm);
            tf.tensor(jsonData.meta);
            tf.tensor(jsonData.timestamps);
            tf.tensor(jsonData.accessCounts);
            tf.tensor(jsonData.surpriseHistory);
        });
        results.json.read = performance.now() - startJsonRead;

        console.log(`JSON: Write=${results.json.write.toFixed(2)}ms, Read=${results.json.read.toFixed(2)}ms, Size=${results.json.size.toFixed(2)}MB`);


        // --- Protobuf Benchmark ---
        console.log('\nTesting Protobuf Storage (New)...');

        // Write Proto
        const startProtoWrite = performance.now();
        await BinaryStorage.save(binPath, state);
        results.proto.write = performance.now() - startProtoWrite;

        // Size Proto
        const binStats = await fs.stat(binPath);
        results.proto.size = binStats.size / (1024 * 1024); // MB

        // Read Proto
        const startProtoRead = performance.now();
        const loadedState = await BinaryStorage.load(binPath);
        // Ensure tensors are created (BinaryStorage does this)
        // Just to be fair, we access data to ensure it's loaded
        await (loadedState.shortTerm as tf.Tensor).data();
        results.proto.read = performance.now() - startProtoRead;

        // Cleanup loaded tensors
        Object.values(loadedState).forEach(t => (t as tf.Tensor).dispose());

        console.log(`Proto: Write=${results.proto.write.toFixed(2)}ms, Read=${results.proto.read.toFixed(2)}ms, Size=${results.proto.size.toFixed(2)}MB`);


        // --- Summary ---
        console.log('\n📊 Benchmark Summary');
        console.table({
            'JSON (Legacy)': {
                'Size (MB)': results.json.size.toFixed(2),
                'Write (ms)': results.json.write.toFixed(2),
                'Read (ms)': results.json.read.toFixed(2)
            },
            'Protobuf (New)': {
                'Size (MB)': results.proto.size.toFixed(2),
                'Write (ms)': results.proto.write.toFixed(2),
                'Read (ms)': results.proto.read.toFixed(2)
            },
            'Improvement': {
                'Size (MB)': `${(results.json.size / results.proto.size).toFixed(1)}x`,
                'Write (ms)': `${(results.json.write / results.proto.write).toFixed(1)}x`,
                'Read (ms)': `${(results.json.read / results.proto.read).toFixed(1)}x`
            }
        });

    } catch (error) {
        console.error('Benchmark failed:', error);
    } finally {
        // Cleanup
        Object.values(state).forEach(t => (t as tf.Tensor).dispose());
        try {
            await fs.unlink(jsonPath);
            await fs.unlink(binPath);
        } catch (e) { }
    }
}

runBenchmark();
