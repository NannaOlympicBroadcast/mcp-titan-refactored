/**
 * @fileoverview Core type definitions for Titan Memory Architecture
 * This file defines the interfaces and types used throughout the implementation
 * of the Titans memory model, including tensor operations, memory states, and
 * model interactions.
 */
import { z } from 'zod';
/**
 * Creates a wrapped tensor from a TensorFlow.js tensor.
 * @param tensor TensorFlow.js tensor to wrap
 * @returns Wrapped tensor
 */
export const wrapTensor = (t) => t;
/**
 * Unwraps a tensor to get the underlying TensorFlow.js tensor.
 * @param tensor Tensor to unwrap
 * @returns Underlying TensorFlow.js tensor
 */
export const unwrapTensor = (t) => t;
// Memory Configuration Schema
export const TitanMemoryConfigSchema = z.object({
    inputDim: z.number().int().positive().default(768),
    hiddenDim: z.number().int().positive().default(512),
    memoryDim: z.number().int().positive().default(1024),
    transformerLayers: z.number().int().positive().max(12).default(6),
    numHeads: z.number().int().positive().default(8),
    ffDimension: z.number().int().positive().default(2048),
    dropoutRate: z.number().min(0).max(0.9).default(0.1),
    maxSequenceLength: z.number().int().positive().default(512),
    memorySlots: z.number().int().positive().default(5000),
    similarityThreshold: z.number().min(0).max(1).default(0.65),
    surpriseDecay: z.number().min(0).max(1).default(0.9),
    pruningInterval: z.number().int().positive().default(1000),
    gradientClip: z.number().positive().default(1.0),
    // Research Paper Extensions
    enableMomentum: z.boolean().default(true).describe("Enable momentum-based memory updates"),
    momentumDecayRate: z.number().min(0).max(1).default(0.9).describe("η_t: Momentum decay parameter"),
    momentumLearningRate: z.number().positive().default(0.001).describe("θ_t: Momentum learning rate"),
    momentumScoreGain: z.number().min(0).max(10).default(0.5).describe("Attention-weighted boost applied to θ_t"),
    momentumScoreToDecay: z.number().min(0).max(1).default(0.2).describe("Attention-weighted boost applied to η_t"),
    momentumSurpriseGain: z.number().min(0).max(10).default(0.25).describe("Scales θ_t based on surprise magnitude"),
    momentumScoreFloor: z.number().min(0).max(1).default(1e-3).describe("Lower bound for attention weights in momentum updates"),
    enableForgettingGate: z.boolean().default(false).describe("Enable learnable forgetting gate"),
    forgettingGateInit: z.number().min(0).max(1).default(0.1).describe("α_t initial value"),
    enableTokenFlow: z.boolean().default(true).describe("Enable token flow tracking"),
    tokenFlowWindow: z.number().int().positive().default(10).describe("Token flow history window size"),
    enableHierarchicalMemory: z.boolean().default(false).describe("Enable hierarchical memory tiers"),
});
export const HopeMemoryConfigSchema = z.object({
    inputDim: z.number().int().positive().default(256),
    hiddenDim: z.number().int().positive().default(192),
    memoryDim: z.number().int().positive().default(256),
    shortTermSlots: z.number().int().positive().default(64),
    longTermSlots: z.number().int().positive().default(256),
    archiveSlots: z.number().int().positive().default(512),
    learningRate: z.number().positive().default(0.001),
    dropoutRate: z.number().min(0).max(1).default(0.1),
    promotionThreshold: z.number().min(0).max(1).default(0.05),
    surpriseRetention: z.number().min(0).max(1).default(0.85),
    routerTopK: z.number().int().positive().max(3).default(2),
    // Compatibility and feature flags (for backward compatibility with TITAN-era code)
    maxSequenceLength: z.number().int().positive().default(512),
    memorySlots: z.number().int().positive().default(256).describe("Total memory capacity (computed from tiers)"),
    transformerLayers: z.number().int().positive().default(6).describe("Legacy config (not used in HOPE)"),
    enableMomentum: z.boolean().default(true).describe("Enable momentum-based memory updates"),
    enableTokenFlow: z.boolean().default(true).describe("Enable token flow tracking"),
    enableForgettingGate: z.boolean().default(false).describe("Enable learnable forgetting gate"),
    baseForgettingRate: z.number().min(0).max(1).default(0.1).describe("Base forgetting rate"),
    surpriseForgettingWeight: z.number().min(0).max(1).default(0.3).describe("Surprise influence on forgetting"),
    consolidationInterval: z.number().int().positive().default(100).describe("Interval between consolidation sweeps"),
    enableHierarchicalMemory: z.boolean().default(true).describe("Enable hierarchical memory tiers (always true for HOPE)"),
    useHierarchicalMemory: z.boolean().default(true).describe("Alias for enableHierarchicalMemory")
});
// Memory Operation Schemas
export const StoreMemoryInput = z.object({
    subject: z.string(),
    relationship: z.string(),
    object: z.string()
});
export const RecallMemoryInput = z.object({
    query: z.string()
});
// Add custom error classes
export class TensorError extends Error {
    constructor(message) {
        super(message);
        this.name = 'TensorError';
    }
}
export class MemoryError extends Error {
    constructor(message) {
        super(message);
        this.name = 'MemoryError';
    }
}
// ====== END WORKFLOW TYPES ======
