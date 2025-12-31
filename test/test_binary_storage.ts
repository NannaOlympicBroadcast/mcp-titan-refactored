import * as tf from '@tensorflow/tfjs-node';
import { BinaryStorage } from '../src/persistence/BinaryStorage.js';
import { IMemoryState } from '../src/types.js';
import * as fs from 'fs/promises';
import * as path from 'path';

async function testBinaryStorage() {
    console.log('Starting BinaryStorage test...');

    // 1. Create a mock MemoryState
    const mockState: IMemoryState = {
        shortTerm: tf.tensor2d([[1, 2], [3, 4]], [2, 2], 'float32'),
        longTerm: tf.tensor2d([[5, 6], [7, 8]], [2, 2], 'float32'),
        meta: tf.tensor1d([0.1, 0.2, 0.3], 'float32'),
        timestamps: tf.tensor1d([100, 200, 300], 'float32'),
        accessCounts: tf.tensor1d([1, 5, 2], 'int32'),
        surpriseHistory: tf.tensor1d([0.5, 0.1], 'float32')
    };

    const testFile = path.join(__dirname, 'test_memory.bin');

    try {
        // 2. Save the state
        console.log('Saving state to:', testFile);
        await BinaryStorage.save(testFile, mockState);
        console.log('Save successful.');

        // 3. Load the state
        console.log('Loading state from:', testFile);
        const loadedState = await BinaryStorage.load(testFile);
        console.log('Load successful.');

        // 4. Verify contents
        let allPassed = true;
        const keys: (keyof IMemoryState)[] = [
            'shortTerm',
            'longTerm',
            'meta',
            'timestamps',
            'accessCounts',
            'surpriseHistory'
        ];

        for (const key of keys) {
            const original = mockState[key];
            const loaded = loadedState[key];

            if (!original) {
                console.error(`❌ Original field missing: ${key}`);
                allPassed = false;
                continue;
            }

            if (!loaded) {
                console.error(`❌ Missing field: ${key}`);
                allPassed = false;
                continue;
            }

            // Check shape if it's a tensor
            if (typeof original === 'object' && 'shape' in original && typeof loaded === 'object' && 'shape' in loaded) {
                const shapeMatch = JSON.stringify(original.shape) === JSON.stringify(loaded.shape);
                if (!shapeMatch) {
                    console.error(`❌ Shape mismatch for ${key}: expected ${original.shape}, got ${loaded.shape}`);
                    allPassed = false;
                }

                // Check data
                const originalData = original.dataSync();
                const loadedData = loaded.dataSync();
                let dataMatch = true;
                if (originalData.length !== loadedData.length) {
                    dataMatch = false;
                } else {
                    for (let i = 0; i < originalData.length; i++) {
                        if (Math.abs(originalData[i] - loadedData[i]) > 1e-6) {
                            dataMatch = false;
                            break;
                        }
                    }
                }

                if (!dataMatch) {
                    console.error(`❌ Data mismatch for ${key}`);
                    allPassed = false;
                } else {
                    console.log(`✅ ${key} verified.`);
                }
            } else if (typeof original === 'number' && typeof loaded === 'number') {
                if (Math.abs(original - loaded) > 1e-6) {
                    console.error(`❌ Value mismatch for ${key}: expected ${original}, got ${loaded}`);
                    allPassed = false;
                } else {
                    console.log(`✅ ${key} verified.`);
                }
            } else {
                console.error(`❌ Type mismatch or unknown type for ${key}`);
                allPassed = false;
            }
        }

        if (allPassed) {
            console.log('🎉 All tests passed!');
        } else {
            console.error('⚠️ Some tests failed.');
        }

    } catch (error) {
        console.error('Test failed with error:', error);
    } finally {
        // Cleanup
        try {
            await fs.unlink(testFile);
            console.log('Cleanup: Test file deleted.');
        } catch (e) {
            // Ignore if file doesn't exist
        }
    }
}

testBinaryStorage();
