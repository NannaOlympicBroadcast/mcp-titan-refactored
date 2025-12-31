import * as protobuf from 'protobufjs';
import * as tf from '@tensorflow/tfjs-node';
import * as fs from 'fs/promises';
import { IMemoryState } from '../types.js';

/**
 * Protobuf schema definition for MemoryState.
 * We use a generic Tensor message to handle all tensor fields consistently.
 */
const PROTO_DEFINITION = `
syntax = "proto3";

message Tensor {
    bytes data = 1;
    repeated int32 shape = 2;
    string dtype = 3;
}

message MemoryState {
    Tensor shortTerm = 1;
    Tensor longTerm = 2;
    Tensor meta = 3;
    Tensor timestamps = 4;
    Tensor accessCounts = 5;
    Tensor surpriseHistory = 6;
}
`;

export class BinaryStorage {
    private static root: protobuf.Root;
    private static MemoryState: protobuf.Type;

    /**
     * Initialize the Protobuf root and types.
     */
    private static initialize() {
        if (!this.root) {
            this.root = protobuf.parse(PROTO_DEFINITION).root;
            this.MemoryState = this.root.lookupType("MemoryState");
        }
    }

    /**
     * Save IMemoryState to a binary file using Protocol Buffers.
     * @param path File path to save to.
     * @param state The memory state to save.
     */
    public static async save(path: string, state: IMemoryState): Promise<void> {
        this.initialize();

        const payload: any = {};
        const tensorFields: (keyof IMemoryState)[] = [
            'shortTerm',
            'longTerm',
            'meta',
            'timestamps',
            'accessCounts',
            'surpriseHistory'
        ];

        for (const field of tensorFields) {
            const tensor = state[field] as tf.Tensor;
            if (tensor) {
                const data = tensor.dataSync(); // Get typed array
                // Convert TypedArray to Buffer for protobufjs
                const buffer = Buffer.from(data.buffer, data.byteOffset, data.byteLength);

                payload[field] = {
                    data: buffer,
                    shape: tensor.shape,
                    dtype: tensor.dtype
                };
            }
        }

        const errMsg = this.MemoryState.verify(payload);
        if (errMsg) throw new Error(`Protobuf verification failed: ${errMsg}`);

        const message = this.MemoryState.create(payload);
        const buffer = this.MemoryState.encode(message).finish();

        await fs.writeFile(path, buffer);
    }

    /**
     * Load IMemoryState from a binary file.
     * @param path File path to load from.
     * @returns Reconstructed IMemoryState.
     */
    public static async load(path: string): Promise<IMemoryState> {
        this.initialize();

        const buffer = await fs.readFile(path);
        const message = this.MemoryState.decode(buffer);
        const object = this.MemoryState.toObject(message, {
            defaults: true,
            arrays: true,
            objects: true
        });

        const state: any = {};
        const tensorFields = [
            'shortTerm',
            'longTerm',
            'meta',
            'timestamps',
            'accessCounts',
            'surpriseHistory'
        ];

        for (const field of tensorFields) {
            const tensorData = object[field];
            if (tensorData && tensorData.data && tensorData.shape) {
                // tensorData.data is a Buffer (or Uint8Array) from protobufjs
                // We need to convert it back to the appropriate TypedArray based on dtype
                const dtype = tensorData.dtype as tf.DataType;
                const shape = tensorData.shape;
                const rawBuffer = tensorData.data;

                let typedArray: tf.TypedArray;

                // Create a view of the buffer
                const arrayBuffer = rawBuffer.buffer.slice(
                    rawBuffer.byteOffset,
                    rawBuffer.byteOffset + rawBuffer.byteLength
                );

                switch (dtype) {
                    case 'float32':
                        typedArray = new Float32Array(arrayBuffer);
                        break;
                    case 'int32':
                        typedArray = new Int32Array(arrayBuffer);
                        break;
                    case 'bool':
                        typedArray = new Uint8Array(arrayBuffer); // TFJS uses Uint8 for bool
                        break;
                    default:
                        throw new Error(`Unsupported dtype: ${dtype}`);
                }

                state[field] = tf.tensor(typedArray, shape, dtype);
            }
        }

        return state as IMemoryState;
    }
}
