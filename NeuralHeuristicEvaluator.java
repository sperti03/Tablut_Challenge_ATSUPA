package it.unibo.ai.didattica.competition.tablut.neural_evaluator;

import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OnnxValue;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtException;
import ai.onnxruntime.OrtSession;
import java.math.BigInteger;
import java.nio.FloatBuffer;
import java.util.Collections;
import java.util.Iterator;

import it.unibo.ai.didattica.competition.tablut.client.BitTablutEngine;
import it.unibo.ai.didattica.competition.tablut.client.BitTablutEngine.BitState;
import it.unibo.ai.didattica.competition.tablut.domain.State.Turn;

public final class NeuralHeuristicEvaluator implements AutoCloseable {

    private static final int BOARD_SIZE = BitTablutEngine.N;
    private static final int CELL_COUNT = BOARD_SIZE * BOARD_SIZE;
    private static final int INPUT_PLANES = 6;
    private static final int SCORE_SCALE = 10000;
    private static final long[] INPUT_SHAPE = new long[] {1, INPUT_PLANES, BOARD_SIZE, BOARD_SIZE};

    private static final float[] CAMP_PLANE = buildCampPlane();
    private static final float[] ESCAPE_PLANE = buildEscapePlane();

    public static final class PolicyValue {
        public final float[] policy;
        public final float value;

        PolicyValue(float[] policy, float value) {
            this.policy = policy;
            this.value = value;
        }
    }

    private final OrtEnvironment environment;
    private final OrtSession session;
    private final String inputName;
    private final String policyOutputName;
    private final String valueOutputName;

    public NeuralHeuristicEvaluator(String modelPath) throws OrtException {
        if (modelPath == null || modelPath.isBlank()) {
            throw new IllegalArgumentException("Model path must not be null or blank");
        }

        OrtEnvironment env = OrtEnvironment.getEnvironment();
        OrtSession.SessionOptions options = new OrtSession.SessionOptions();

        try {
            OrtSession newSession = env.createSession(modelPath, options);
            Iterator<String> inputs = newSession.getInputNames().iterator();
            if (!inputs.hasNext()) {
                newSession.close();
                throw new IllegalStateException("ONNX model exposes no inputs");
            }
            Iterator<String> outputs = newSession.getOutputNames().iterator();
            if (!outputs.hasNext()) {
                newSession.close();
                throw new IllegalStateException("ONNX model exposes no outputs");
            }
            String firstOutput = outputs.next();
            if (!outputs.hasNext()) {
                newSession.close();
                throw new IllegalStateException("Expected policy and value outputs in ONNX model");
            }
            String secondOutput = outputs.next();
            if ("value".equals(firstOutput) && "policy".equals(secondOutput)) {
                this.policyOutputName = secondOutput;
                this.valueOutputName = firstOutput;
            } else {
                this.policyOutputName = firstOutput;
                this.valueOutputName = secondOutput;
            }
            this.environment = env;
            this.session = newSession;
            this.inputName = inputs.next();
        } finally {
            closeSilently(options);
        }
    }

    public PolicyValue infer(BitState state) throws OrtException {
        float[] encoded = encode(state);
        try (OnnxTensor tensor = OnnxTensor.createTensor(environment, FloatBuffer.wrap(encoded), INPUT_SHAPE);
             OrtSession.Result result = session.run(Collections.singletonMap(inputName, tensor))) {
            OnnxValue policyValue = result.get(policyOutputName)
                .orElseThrow(() -> new IllegalStateException("Missing policy output"));
            OnnxValue valueValue = result.get(valueOutputName)
                .orElseThrow(() -> new IllegalStateException("Missing value output"));
            float[] policy = extractPolicy(policyValue.getValue());
            float value = extractValue(valueValue.getValue());
            return new PolicyValue(policy, value);
        }
    }

    public int scoreForRole(BitState state, Turn perspective) throws OrtException {
        PolicyValue pv = infer(state);
        return scoreFromRaw(state, pv.value, perspective);
    }

    public int scoreFromRaw(BitState state, float rawValue, Turn perspective) {
        float whitePerspective = (state.whiteToMove ? 1f : -1f) * rawValue;
        float myPerspective = perspective == Turn.WHITE ? whitePerspective : -whitePerspective;
        return Math.round(myPerspective * SCORE_SCALE);
    }

    private float[] extractPolicy(Object raw) {
        if (raw == null) {
            throw new IllegalStateException("Policy output tensor is null");
        }
        if (raw instanceof float[]) {
            float[] array = (float[]) raw;
            if (array.length == 0) {
                throw new IllegalStateException("Empty policy tensor");
            }
            return array.clone();
        }
        if (raw instanceof float[][]) {
            float[][] array = (float[][]) raw;
            if (array.length == 0 || array[0].length == 0) {
                throw new IllegalStateException("Empty policy tensor");
            }
            float[] row = array[0];
            float[] copy = new float[row.length];
            System.arraycopy(row, 0, copy, 0, row.length);
            return copy;
        }
        throw new IllegalStateException("Unsupported policy output type: " + raw.getClass().getName());
    }

    private float extractValue(Object raw) {
        if (raw == null) {
            throw new IllegalStateException("Value output tensor is null");
        }
        if (raw instanceof float[]) {
            float[] array = (float[]) raw;
            if (array.length == 0) throw new IllegalStateException("Empty output tensor");
            return array[0];
        }
        if (raw instanceof float[][]) {
            float[][] array = (float[][]) raw;
            if (array.length == 0 || array[0].length == 0) {
                throw new IllegalStateException("Empty output tensor");
            }
            return array[0][0];
        }
        throw new IllegalStateException("Unsupported value output type: " + raw.getClass().getName());
    }

    private float[] encode(BitState state) {
        float[] buffer = new float[INPUT_PLANES * CELL_COUNT];
        writeMaskPlane(state.white, buffer, 0);
        writeMaskPlane(state.black, buffer, 1);
        writeMaskPlane(state.king, buffer, 2);
        System.arraycopy(CAMP_PLANE, 0, buffer, 3 * CELL_COUNT, CELL_COUNT);
        System.arraycopy(ESCAPE_PLANE, 0, buffer, 4 * CELL_COUNT, CELL_COUNT);
        fillConstantPlane(buffer, 5, state.whiteToMove ? 1f : 0f);
        return buffer;
    }

    private void writeMaskPlane(BigInteger mask, float[] target, int planeIndex) {
        int offset = planeIndex * CELL_COUNT;
        for (int idx = 0; idx < CELL_COUNT; idx++) {
            target[offset + idx] = mask.testBit(idx) ? 1f : 0f;
        }
    }

    private void fillConstantPlane(float[] target, int planeIndex, float value) {
        int offset = planeIndex * CELL_COUNT;
        for (int idx = 0; idx < CELL_COUNT; idx++) {
            target[offset + idx] = value;
        }
    }

    private static float[] buildCampPlane() {
        float[] plane = new float[CELL_COUNT];
        BigInteger mask = BitTablutEngine.CITADEL_MASK.or(BitTablutEngine.bit(BitTablutEngine.THRONE_IDX));
        for (int idx = 0; idx < CELL_COUNT; idx++) {
            if (mask.testBit(idx)) {
                plane[idx] = 1f;
            }
        }
        return plane;
    }

    private static float[] buildEscapePlane() {
        float[] plane = new float[CELL_COUNT];
        for (int r = 0; r < BOARD_SIZE; r++) {
            for (int c = 0; c < BOARD_SIZE; c++) {
                if (r == 0 || r == BOARD_SIZE - 1 || c == 0 || c == BOARD_SIZE - 1) {
                    plane[r * BOARD_SIZE + c] = 1f;
                }
            }
        }
        return plane;
    }

    @Override
    public void close() {
        if (session == null) {
            return;
        }
        try {
            session.close();
        } catch (OrtException e) {
            System.err.println("[NN] Failed to close ONNX session: " + e.getMessage());
        }
    }

    private static void closeSilently(AutoCloseable closeable) {
        if (closeable == null) {
            return;
        }
        try {
            closeable.close();
        } catch (Exception ignored) {
        }
    }
}
