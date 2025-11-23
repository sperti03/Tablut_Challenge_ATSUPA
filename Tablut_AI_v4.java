package it.unibo.ai.didattica.competition.tablut.client;

import java.io.IOException;
import java.net.UnknownHostException;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Random;
import java.util.concurrent.TimeoutException;

import ai.onnxruntime.OrtException;
import it.unibo.ai.didattica.competition.tablut.client.BitTablutEngine.BitState;
import it.unibo.ai.didattica.competition.tablut.client.BitTablutEngine.Move;
import it.unibo.ai.didattica.competition.tablut.dataset.DatasetRecorder;
import it.unibo.ai.didattica.competition.tablut.domain.Action;
import it.unibo.ai.didattica.competition.tablut.domain.State;
import it.unibo.ai.didattica.competition.tablut.domain.State.Turn;
import it.unibo.ai.didattica.competition.tablut.domain.StateBrandub;
import it.unibo.ai.didattica.competition.tablut.domain.StateTablut;
import it.unibo.ai.didattica.competition.tablut.neural_evaluator.NeuralHeuristicEvaluator;
import it.unibo.ai.didattica.competition.tablut.neural_evaluator.NeuralHeuristicEvaluator.PolicyValue;

public class Tablut_AI_v4 extends TablutClient {

    private static final double CP_UCT = 1.3;
    private static final double DIRICHLET_ALPHA = 0.3;
    private static final double DIRICHLET_EPSILON = 0.25;
    private static final double EPS = 1e-9;
    private static final double OPENING_TEMPERATURE = 0.0;
    private static final double LATE_TEMPERATURE = 0.0;
    private static final int TEMPERATURE_PLY_LIMIT = 12;

    private final Random rand = new Random();
    private final DatasetRecorder datasetRecorder;
    private final NeuralHeuristicEvaluator neuralHeuristic;

    private Turn myRole;
    private long startTime;
    private int timeoutSeconds;
    private int game;
    private int plyCounter = 0;
    private final boolean rootDirichletNoise;

    public Tablut_AI_v4(String player, String name, int gameChosen, int timeout, String ipAddress, String datasetDir, String modelPath) throws UnknownHostException, IOException {
        super(player, name, timeout, ipAddress);
        this.game = gameChosen;
        this.timeoutSeconds = timeout;
        this.datasetRecorder = new DatasetRecorder(datasetDir);
        this.rootDirichletNoise = datasetDir != null && !datasetDir.isBlank();
        try {
            this.neuralHeuristic = new NeuralHeuristicEvaluator(modelPath);
        } catch (OrtException | IllegalArgumentException e) {
            System.err.println("[NN] Failed to load neural heuristic model: " + e.getMessage());
            throw new IOException("Failed to load neural heuristic model", e);
        }
    }

    public static void main(String[] args) throws UnknownHostException, IOException, ClassNotFoundException {
        int gametype = 4;
        String role = "";
        String name = "ATSUPA";
        int timeout = 60;
        String ipAddress = "localhost";
        String datasetDir = null;
        String modelPath = "models/v2/model_v2.onnx";
        
        if (args.length < 3) {
            System.out.println("You must specify which player you are (WHITE or BLACK), the timeout in seconds and the IP address of the server");
            System.exit(-1);
        }

        role = args[0];
        timeout = Integer.parseInt(args[1]);
        ipAddress = args[2];

        Tablut_AI_v4 client = new Tablut_AI_v4(role, name, gametype, timeout, ipAddress, datasetDir, modelPath);
        client.run();
    }

    @Override
    public void run() {
        try {
            this.declareName();
        } catch (Exception e) {
            e.printStackTrace();
        }

        State state;
        switch (this.game) {
        case 1:
            state = new StateTablut();
            break;
        case 2:
            state = new StateTablut();
            break;
        case 3:
            state = new StateBrandub();
            break;
        case 4:
            state = new StateTablut();
            state.setTurn(State.Turn.WHITE);
            System.out.println("Ashton Tablut game");
            break;
        default:
            System.out.println("Error in game selection");
            System.exit(4);
            return;
        }

        System.out.println("You are player " + this.getPlayer().toString() + "!");
        this.myRole = this.getPlayer();

        while (true) {
            try {
                this.read();
            } catch (ClassNotFoundException | IOException e1) {
                e1.printStackTrace();
                System.exit(1);
            }

            System.out.println("Current state:");
            state = this.getCurrentState();
            System.out.println(state.toString());

            startTime = System.currentTimeMillis();

            if (this.getPlayer().equals(Turn.WHITE)) {
                if (this.getCurrentState().getTurn().equals(StateTablut.Turn.WHITE)) {
                    Action chosen = selectBestAction(state);
                    if (chosen != null) {
                        System.out.println("Mossa scelta: " + chosen);
                        try {
                            recordSample(state, chosen);
                            this.write(chosen);
                            afterMoveSent();
                        } catch (ClassNotFoundException | IOException e) {
                            e.printStackTrace();
                        }
                    } else {
                        fallbackRandom(state);
                    }
                } else if (state.getTurn().equals(StateTablut.Turn.BLACK)) {
                    System.out.println("Waiting for your opponent move... ");
                } else if (state.getTurn().equals(StateTablut.Turn.WHITEWIN)) {
                    finalizeDataset(+1);
                    System.out.println("YOU WIN!");
                    System.exit(0);
                } else if (state.getTurn().equals(StateTablut.Turn.BLACKWIN)) {
                    finalizeDataset(-1);
                    System.out.println("YOU LOSE!");
                    System.exit(0);
                } else if (state.getTurn().equals(StateTablut.Turn.DRAW)) {
                    finalizeDataset(0);
                    System.out.println("DRAW!");
                    System.exit(0);
                }
            } else {
                if (this.getCurrentState().getTurn().equals(StateTablut.Turn.BLACK)) {
                        Action chosen = selectBestAction(state);
                    if (chosen != null) {
                        System.out.println("Mossa scelta: " + chosen);
                        try {
                            recordSample(state, chosen);
                            this.write(chosen);
                            afterMoveSent();
                        } catch (ClassNotFoundException | IOException e) {
                            e.printStackTrace();
                        }
                    } else {
                        fallbackRandom(state);
                    }
                } else if (state.getTurn().equals(StateTablut.Turn.WHITE)) {
                    System.out.println("Waiting for your opponent move... ");
                } else if (state.getTurn().equals(StateTablut.Turn.WHITEWIN)) {
                    finalizeDataset(+1);
                    System.out.println("YOU LOSE!");
                    System.exit(0);
                } else if (state.getTurn().equals(StateTablut.Turn.BLACKWIN)) {
                    finalizeDataset(-1);
                    System.out.println("YOU WIN!");
                    System.exit(0);
                } else if (state.getTurn().equals(StateTablut.Turn.DRAW)) {
                    finalizeDataset(0);
                    System.out.println("DRAW!");
                    System.exit(0);
                }
            }
        }
    }

    private Action selectBestAction(State root) {
        try {
            return selectBestActionBit(root);
        } catch (TimeoutException te) {
            return null;
        } catch (Exception e) {
            e.printStackTrace();
            return null;
        }
    }

    private Action selectBestActionBit(State root) throws TimeoutException {
        BitState bitRoot = BitTablutEngine.fromState(root);
        MctsNode rootNode = new MctsNode(bitRoot, null, null);
        int iterations = 0;
        while (true) {
            try {
                runMctsIteration(rootNode);
                iterations++;
            } catch (TimeoutException te) {
                break;
            }
        }

        if (!rootNode.expanded) {
            double fallbackValue = expandAndEvaluate(rootNode);
            backpropagate(rootNode, fallbackValue);
        }

        Move bestMove = selectActionFromRoot(rootNode);
        System.out.println("[MCTS] iterations: " + iterations + ", best visits: " + (bestMove == null ? 0 : getVisitsForMove(rootNode, bestMove)));
        if (bestMove == null) {
            return randomMove(root);
        }
        return bestMove.toAction(root);
    }

    private void runMctsIteration(MctsNode rootNode) throws TimeoutException {
        checkTime();
        MctsNode node = rootNode;
        while (node.expanded && node.state.outcome == 0) {
            MctsChild edge = selectChild(node);
            if (edge == null) {
                double terminalValue = terminalValueFor(node.state);
                backpropagate(node, terminalValue);
                return;
            }
            node = getOrCreateChild(node, edge);
            checkTime();
        }

        double value;
        if (node.state.outcome != 0) {
            value = terminalValueFor(node.state);
        } else {
            value = expandAndEvaluate(node);
        }
        backpropagate(node, value);
    }

    private MctsChild selectChild(MctsNode node) {
        if (node.children.isEmpty()) {
            return null;
        }
        double bestScore = Double.NEGATIVE_INFINITY;
        MctsChild best = null;
        double sqrt = Math.sqrt(Math.max(1, node.visitCount));
        for (MctsChild child : node.children) {
            double q = child.visitCount == 0 ? 0.0 : child.valueSum / child.visitCount;
            double u = CP_UCT * child.prior * sqrt / (1.0 + child.visitCount);
            double score = q + u;
            if (score > bestScore) {
                bestScore = score;
                best = child;
            }
        }
        return best;
    }

    private MctsNode getOrCreateChild(MctsNode parent, MctsChild edge) {
        if (edge.child == null) {
            BitState childState = BitTablutEngine.apply(parent.state, edge.move);
            edge.child = new MctsNode(childState, parent, edge);
        }
        return edge.child;
    }

    private double expandAndEvaluate(MctsNode node) throws TimeoutException {
        checkTime();
        if (node.state.outcome != 0) {
            node.expanded = true;
            node.children = new ArrayList<>();
            return terminalValueFor(node.state);
        }

        List<Move> legal = BitTablutEngine.generate(node.state);
        if (legal.isEmpty()) {
            node.expanded = true;
            node.children = new ArrayList<>();
            return -1.0;
        }

        PolicyValue pv = safeInfer(node.state);
        float[] logits = pv != null ? pv.policy : null;
        double[] priors = buildPriors(legal, logits);
        node.children = new ArrayList<>(legal.size());
        for (int i = 0; i < legal.size(); i++) {
            node.children.add(new MctsChild(legal.get(i), priors[i]));
        }
        node.expanded = true;
        if (rootDirichletNoise && node.parent == null) {
            applyDirichletNoise(node);
        }
        double value = pv != null ? clamp(pv.value, -1.0, 1.0) : 0.0;
        return value;
    }

    private void backpropagate(MctsNode node, double value) {
        MctsNode current = node;
        double v = value;
        while (current != null) {
            current.visitCount++;
            current.valueSum += v;
            if (current.incomingEdge != null) {
                current.incomingEdge.visitCount++;
                current.incomingEdge.valueSum += -v;
            }
            v = -v;
            current = current.parent;
        }
    }

    private Move selectMostVisited(MctsNode node) {
        if (node.children.isEmpty()) {
            return null;
        }
        MctsChild best = null;
        int bestVisits = Integer.MIN_VALUE;
        double bestValue = Double.NEGATIVE_INFINITY;
        for (MctsChild child : node.children) {
            int visits = child.visitCount;
            double value = visits == 0 ? child.prior : child.valueSum / visits;
            if (visits > bestVisits || (visits == bestVisits && value > bestValue)) {
                bestVisits = visits;
                bestValue = value;
                best = child;
            }
        }
        return best != null ? best.move : null;
    }

    private Move selectActionFromRoot(MctsNode node) {
        double temperature = currentTemperature();
        if (temperature <= 1e-6) {
            return selectMostVisited(node);
        }
        if (node.children.isEmpty()) {
            return null;
        }
        double[] weights = new double[node.children.size()];
        double sum = 0.0;
        for (int i = 0; i < node.children.size(); i++) {
            MctsChild child = node.children.get(i);
            double visitScore = Math.max(child.visitCount, EPS);
            double w = Math.pow(visitScore, 1.0 / temperature);
            weights[i] = w;
            sum += w;
        }
        if (sum <= EPS) {
            return selectMostVisited(node);
        }
        double target = rand.nextDouble() * sum;
        double cumulative = 0.0;
        for (int i = 0; i < node.children.size(); i++) {
            cumulative += weights[i];
            if (target <= cumulative) {
                return node.children.get(i).move;
            }
        }
        return node.children.get(node.children.size() - 1).move;
    }

    private double currentTemperature() {
        if (plyCounter < TEMPERATURE_PLY_LIMIT) {
            return OPENING_TEMPERATURE;
        }
        return LATE_TEMPERATURE;
    }

    private int getVisitsForMove(MctsNode node, Move move) {
        for (MctsChild child : node.children) {
            if (child.move == move) {
                return child.visitCount;
            }
        }
        return 0;
    }

    private double[] buildPriors(List<Move> legal, float[] logits) {
        if (logits == null || logits.length == 0) {
            double[] uniform = new double[legal.size()];
            Arrays.fill(uniform, 1.0 / legal.size());
            return uniform;
        }
        double[] priors = new double[legal.size()];
        double maxLogit = Double.NEGATIVE_INFINITY;
        for (int i = 0; i < legal.size(); i++) {
            maxLogit = Math.max(maxLogit, policyScore(logits, legal.get(i)));
        }
        double sum = 0.0;
        for (int i = 0; i < legal.size(); i++) {
            double exp = Math.exp(policyScore(logits, legal.get(i)) - maxLogit);
            priors[i] = exp;
            sum += exp;
        }
        if (sum <= EPS) {
            Arrays.fill(priors, 1.0 / legal.size());
            return priors;
        }
        for (int i = 0; i < priors.length; i++) {
            priors[i] /= sum;
        }
        return priors;
    }

    private void applyDirichletNoise(MctsNode node) {
        if (node.children.isEmpty()) {
            return;
        }
        double[] noise = sampleDirichlet(node.children.size(), DIRICHLET_ALPHA);
        for (int i = 0; i < node.children.size(); i++) {
            MctsChild child = node.children.get(i);
            child.prior = (1 - DIRICHLET_EPSILON) * child.prior + DIRICHLET_EPSILON * noise[i];
        }
    }

    private double[] sampleDirichlet(int size, double alpha) {
        double[] sample = new double[size];
        double sum = 0.0;
        for (int i = 0; i < size; i++) {
            double value = sampleGamma(alpha);
            sample[i] = value;
            sum += value;
        }
        if (sum <= EPS) {
            Arrays.fill(sample, 1.0 / size);
            return sample;
        }
        for (int i = 0; i < size; i++) {
            sample[i] /= sum;
        }
        return sample;
    }

    private double sampleGamma(double alpha) {
        if (alpha <= 0.0) {
            throw new IllegalArgumentException("Alpha must be positive");
        }
        if (alpha < 1.0) {
            double u = rand.nextDouble();
            return sampleGamma(alpha + 1.0) * Math.pow(u, 1.0 / alpha);
        }
        double d = alpha - 1.0 / 3.0;
        double c = 1.0 / Math.sqrt(9.0 * d);
        while (true) {
            double x;
            double v;
            do {
                x = rand.nextGaussian();
                v = 1.0 + c * x;
            } while (v <= 0.0);
            v = v * v * v;
            double u = rand.nextDouble();
            if (u < 1.0 - 0.0331 * x * x * x * x) {
                return d * v;
            }
            if (Math.log(u) < 0.5 * x * x + d * (1.0 - v + Math.log(v))) {
                return d * v;
            }
        }
    }

    private double terminalValueFor(BitState state) {
        if (state.outcome == 0) {
            return 0.0;
        }
        if (state.outcome == +1) {
            return state.whiteToMove ? 1.0 : -1.0;
        }
        if (state.outcome == -1) {
            return state.whiteToMove ? -1.0 : 1.0;
        }
        return 0.0;
    }

    private PolicyValue safeInfer(BitState state) {
        try {
            return neuralHeuristic.infer(state);
        } catch (OrtException | RuntimeException e) {
            System.err.println("[NN] Policy inference failed!" + e.getMessage());
            return null;
        }
    }

    private float policyScore(float[] logits, Move move) {
        int idx = move.from * BitTablutEngine.SIZE + move.to;
        if (idx < 0 || idx >= logits.length) {
            return Float.NEGATIVE_INFINITY;
        }
        return logits[idx];
    }

    private double clamp(double value, double min, double max) {
        return Math.max(min, Math.min(max, value));
    }

    private void fallbackRandom(State state) {
        System.out.println("No valid move found by selector, falling back to random move...");
        Action a = randomMove(state);
        if (a != null) {
            System.out.println("Mossa scelta (fallback): " + a);
            try {
                recordSample(state, a);
                this.write(a);
                afterMoveSent();
            } catch (Exception ex) {
                ex.printStackTrace();
            }
        }
    }

    private Action randomMove(State state) {
        BitState bitState = BitTablutEngine.fromState(state);
        List<Move> legal = BitTablutEngine.generate(bitState);
        if (legal.isEmpty()) {
            return null;
        }
        Move m = legal.get(rand.nextInt(legal.size()));
        return m.toAction(state);
    }

    private void recordSample(State state, Action action) {
        if (action == null) {
            return;
        }
        BitState bitState = BitTablutEngine.fromState(state);
        int fromIdx = BitTablutEngine.idx(action.getRowFrom(), action.getColumnFrom());
        int toIdx = BitTablutEngine.idx(action.getRowTo(), action.getColumnTo());
        datasetRecorder.record(bitState, fromIdx, toIdx, plyCounter);
    }

    private void checkTime() throws TimeoutException {
        double elapsed = (System.currentTimeMillis() - startTime) / 1000.0;
        if (elapsed >= timeoutSeconds * 0.96) {
            throw new TimeoutException();
        }
    }

    private void afterMoveSent() {
        plyCounter++;
    }

    private void finalizeDataset(int whiteOutcome) {
        datasetRecorder.completeGame(whiteOutcome);
    }

    private static final class MctsNode {
        final BitState state;
        final MctsNode parent;
        final MctsChild incomingEdge;
        List<MctsChild> children = new ArrayList<>();
        boolean expanded = false;
        int visitCount = 0;
        double valueSum = 0.0;

        MctsNode(BitState state, MctsNode parent, MctsChild incomingEdge) {
            this.state = state;
            this.parent = parent;
            this.incomingEdge = incomingEdge;
        }
    }

    private static final class MctsChild {
        final Move move;
        double prior;
        MctsNode child;
        int visitCount = 0;
        double valueSum = 0.0;

        MctsChild(Move move, double prior) {
            this.move = move;
            this.prior = prior;
        }
    }
}
