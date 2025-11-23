package it.unibo.ai.didattica.competition.tablut.client;

import java.math.BigInteger;
import java.util.ArrayList;
import java.util.HashSet;
import java.util.List;
import java.util.Set;

import it.unibo.ai.didattica.competition.tablut.domain.Action;
import it.unibo.ai.didattica.competition.tablut.domain.State;
import it.unibo.ai.didattica.competition.tablut.domain.State.Pawn;
import it.unibo.ai.didattica.competition.tablut.domain.State.Turn;

/*
 * Logica di gioco di movimento, cattura e vittoria sconfitta riadattata
 * per lo stato tripla mask da 81 bit
 */

public final class BitTablutEngine {
    public static final int N = 9;
    public static final int SIZE = N * N; // 81

    public static final int THRONE_R = 4, THRONE_C = 4; // e5
    public static final int THRONE_IDX = idx(THRONE_R, THRONE_C);
    public static final BigInteger THRONE_MASK = bit(THRONE_IDX);

    // Celle delle Citadels (seguendo le regole Ashton)
    private static final Set<Integer> CITADEL_SET = new HashSet<>();
    public static final BigInteger CITADEL_MASK;
    // Gate citadels che non contano come supporto per le catture bianche
    private static final Set<Integer> GATE_SET = new HashSet<>(); // i5, e1, e9, a5

    static {
        // Citadels
        addCit("a4"); addCit("a5"); addCit("a6"); addCit("b5");
        addCit("d1"); addCit("e1"); addCit("f1"); addCit("e2");
        addCit("i4"); addCit("i5"); addCit("i6"); addCit("h5");
        addCit("d9"); addCit("e9"); addCit("f9"); addCit("e8");
        BigInteger m = BigInteger.ZERO;
        for (int i : CITADEL_SET) m = m.setBit(i);
        CITADEL_MASK = m;
        // Gates
        GATE_SET.add(algebraicToIndex("i5"));
        GATE_SET.add(algebraicToIndex("e1"));
        GATE_SET.add(algebraicToIndex("e9"));
        GATE_SET.add(algebraicToIndex("a5"));
    }

    private static void addCit(String alg) {
        CITADEL_SET.add(algebraicToIndex(alg));
    }

    public static int idx(int r, int c) {
        return r * N + c;
    }

    public static int row(int idx) {
        return idx / N;
    }

    public static int col(int idx) {
        return idx % N;
    }

    public static BigInteger bit(int idx) {
        return BigInteger.ONE.shiftLeft(idx);
    }

    public static boolean isOnEdge(int idx) {
        int r = row(idx), c = col(idx);
        return r == 0 || r == N - 1 || c == 0 || c == N - 1;
    }

    public static boolean isCitadel(int idx) {
        return CITADEL_SET.contains(idx);
    }

    public static boolean isGate(int idx) {
        return GATE_SET.contains(idx);
    }

    public static int algebraicToIndex(String alg) {
        // alg like "e5" -> c='e' (0=a), r='5' (1-based, top=1)
        char file = Character.toLowerCase(alg.charAt(0));
        int col = file - 'a';
        int row = (alg.charAt(1) - '1');
        return idx(row, col);
    }

    // ===== Data structures =====
    public static final class BitState {
        public final BigInteger white; // pedine white
        public final BigInteger black; // pedine black
        public final BigInteger king; // pedina king
        public final boolean whiteToMove;
        // outcome: 0 ongoing, +1 white win, -1 black win
        public final int outcome;

        public BitState(BigInteger white, BigInteger black, BigInteger king, boolean whiteToMove) {
            this(white, black, king, whiteToMove, 0);
        }

        private BitState(BigInteger white, BigInteger black, BigInteger king, boolean whiteToMove, int outcome) {
            this.white = white;
            this.black = black;
            this.king = king;
            this.whiteToMove = whiteToMove;
            this.outcome = outcome;
        }

        public BigInteger occupancy() {
            return white.or(black).or(king);
        }

        public BitState withTurnToggled() {
            return new BitState(white, black, king, !whiteToMove, outcome);
        }

        public BitState withOutcome(int out) {
            if (outcome == out) return this;
            return new BitState(white, black, king, whiteToMove, out);
        }
    }

    public static final class Move {
        public final int from, to;

        public Move(int f, int t) {
            this.from = f;
            this.to = t;
        }

        @Override
        public String toString() {
            return "(" + from + "->" + to + ")";
        }

        public Action toAction(State s) {
            String from = s.getBox(row(this.from), col(this.from));
            String to = s.getBox(row(this.to), col(this.to));

            try {
                return new Action(from, to, s.getTurn());
            } catch (Exception e) {
                return null;
            }
        }
    }

    // ===== State translation =====
    public static BitState fromState(State state) {
        BigInteger white = BigInteger.ZERO;
        BigInteger black = BigInteger.ZERO;
        BigInteger king = BigInteger.ZERO;
        for (int r = 0; r < state.getBoard().length; r++) {
            for (int c = 0; c < state.getBoard().length; c++) {
                int idx = BitTablutEngine.idx(r, c);
                Pawn pawn = state.getPawn(r, c);
                if (pawn.equalsPawn(Pawn.WHITE.toString())) {
                    white = white.setBit(idx);
                } else if (pawn.equalsPawn(Pawn.BLACK.toString())) {
                    black = black.setBit(idx);
                } else if (pawn.equalsPawn(Pawn.KING.toString())) {
                    king = king.setBit(idx);
                }
            }
        }
        boolean whiteToMove = state.getTurn() == Turn.WHITE;
        return new BitState(white, black, king, whiteToMove);
    }

    // ===== Move generation =====
    public static List<Move> generate(BitState s) {
        List<Move> moves = new ArrayList<>();
        BigInteger myPawns = s.whiteToMove ? s.white.or(s.king) : s.black;
        BigInteger occ = s.occupancy();
        for (BigInteger mm = myPawns; mm.signum() != 0;) {
            int i = mm.getLowestSetBit();
            mm = mm.clearBit(i);
            boolean fromCit = isCitadel(i);
            int r = row(i), c = col(i);
            // quattro direzioni
            // up
            for (int rr = r - 1; rr >= 0; rr--) {
                int j = idx(rr, c);
                if (j == THRONE_IDX) break; // non può entrare nel trono
                if (!fromCit && isCitadel(j)) break; // non può attraversare le citadels se sta fuori da esse
                if (occ.testBit(j)) break; // occupato
                if (fromCit && isCitadel(j)) {
                    // citadel->citadel max distance 5
                    if (r - rr > 5) continue; // skip, ma può continuare oltre
                }
                moves.add(new Move(i, j));
            }
            // down
            for (int rr = r + 1; rr < N; rr++) {
                int j = idx(rr, c);
                if (j == THRONE_IDX) break;
                if (!fromCit && isCitadel(j)) break;
                if (occ.testBit(j)) break;
                if (fromCit && isCitadel(j)) {
                    if (rr - r > 5) continue;
                }
                moves.add(new Move(i, j));
            }
            // left
            for (int cc = c - 1; cc >= 0; cc--) {
                int j = idx(r, cc);
                if (j == THRONE_IDX) break;
                if (!fromCit && isCitadel(j)) break;
                if (occ.testBit(j)) break;
                if (fromCit && isCitadel(j)) {
                    if (c - cc > 5) continue;
                }
                moves.add(new Move(i, j));
            }
            // right
            for (int cc = c + 1; cc < N; cc++) {
                int j = idx(r, cc);
                if (j == THRONE_IDX) break;
                if (!fromCit && isCitadel(j)) break;
                if (occ.testBit(j)) break;
                if (fromCit && isCitadel(j)) {
                    if (cc - c > 5) continue;
                }
                moves.add(new Move(i, j));
            }
        }
        return moves;
    }

    // ===== Apply move + captures =====
    public static BitState apply(BitState s, Move m) {
        if (s.outcome != 0) return s; // terminale, no ulteriori mosse
        BigInteger occ = s.occupancy();
        if (occ.testBit(m.to)) return s; // illegale

        boolean moveWhite = s.whiteToMove;
        boolean isKing = s.king.testBit(m.from);
        BigInteger white = s.white, black = s.black, king = s.king;

        // muovi pezzo
        if (isKing) {
            king = king.clearBit(m.from).setBit(m.to);
        } else if (moveWhite) {
            white = white.clearBit(m.from).setBit(m.to);
        } else {
            black = black.clearBit(m.from).setBit(m.to);
        }

        BitState afterMove = new BitState(white, black, king, !s.whiteToMove);

        // White win per positioning del Re
        if (isKing && isOnEdge(m.to)) {
            return afterMove.withOutcome(+1);
        }

        // Cattura
        if (moveWhite) {
            afterMove = captureByWhite(afterMove, m.to);
        } else {
            afterMove = captureByBlack(afterMove, m.to);
        }

        return afterMove;
    }

    private static BitState captureByWhite(BitState s, int to) {
        BigInteger whiteOrKing = s.white.or(s.king);
        BigInteger black = s.black;
        // per ogni direzione, se il nero è adiacente e si supporta la cattura, rimuovi il nero adiacente
        int r = row(to), c = col(to);
        // right
        if (c < N - 2) {
            int adj = idx(r, c + 1), anc = idx(r, c + 2);
            if (black.testBit(adj)) {
                if (whiteOrKing.testBit(anc) || anc == THRONE_IDX || (isCitadel(anc) && !isGate(anc))) {
                    black = black.clearBit(adj);
                }
            }
        }
        // left
        if (c > 1) {
            int adj = idx(r, c - 1), anc = idx(r, c - 2);
            if (black.testBit(adj)) {
                if (whiteOrKing.testBit(anc) || anc == THRONE_IDX || (isCitadel(anc) && !isGate(anc))) {
                    black = black.clearBit(adj);
                }
            }
        }
        // up
        if (r > 1) {
            int adj = idx(r - 1, c), anc = idx(r - 2, c);
            if (black.testBit(adj)) {
                if (whiteOrKing.testBit(anc) || anc == THRONE_IDX || (isCitadel(anc) && !isGate(anc))) {
                    black = black.clearBit(adj);
                }
            }
        }
        // down
        if (r < N - 2) {
            int adj = idx(r + 1, c), anc = idx(r + 2, c);
            if (black.testBit(adj)) {
                if (whiteOrKing.testBit(anc) || anc == THRONE_IDX || (isCitadel(anc) && !isGate(anc))) {
                    black = black.clearBit(adj);
                }
            }
        }
        return new BitState(s.white, black, s.king, s.whiteToMove, s.outcome);
    }

    private static BitState captureByBlack(BitState s, int to) {
        BigInteger white = s.white;
        BigInteger black = s.black;
        BigInteger king = s.king;
        int r = row(to), c = col(to);

        // cattura pedine bianche come da standard
        // right
        if (c < N - 2) {
            int adj = idx(r, c + 1), anc = idx(r, c + 2);
            if (white.testBit(adj)) {
                if (black.testBit(anc) || anc == THRONE_IDX || isCitadel(anc)) white = white.clearBit(adj);
            }
        }
        // left
        if (c > 1) {
            int adj = idx(r, c - 1), anc = idx(r, c - 2);
            if (white.testBit(adj)) {
                if (black.testBit(anc) || anc == THRONE_IDX || isCitadel(anc)) white = white.clearBit(adj);
            }
        }
        // up
        if (r > 1) {
            int adj = idx(r - 1, c), anc = idx(r - 2, c);
            if (white.testBit(adj)) {
                if (black.testBit(anc) || anc == THRONE_IDX || isCitadel(anc)) white = white.clearBit(adj);
            }
        }
        // down
        if (r < N - 2) {
            int adj = idx(r + 1, c), anc = idx(r + 2, c);
            if (white.testBit(adj)) {
                if (black.testBit(anc) || anc == THRONE_IDX || isCitadel(anc)) white = white.clearBit(adj);
            }
        }

        // Cattura del King (Regole speciali)
        int k = king.getLowestSetBit();
        if (k >= 0) {
            if (c < N - 1 && k == idx(r, c + 1)) {
                if (kingOnThroneCapturedRight(black)) return new BitState(white, black, BigInteger.ZERO, s.whiteToMove, -1);
                if (kingAdjacentThroneCaptured(idx(r, c + 1), black, Orientation.RIGHT))
                    return new BitState(white, black, BigInteger.ZERO, s.whiteToMove, -1);
                if (c < N - 2) {
                    int anc = idx(r, c + 2);
                    if (black.testBit(anc) || isCitadel(anc)) return new BitState(white, black, BigInteger.ZERO, s.whiteToMove, -1);
                }
            }
            if (c > 0 && k == idx(r, c - 1)) {
                if (kingOnThroneCapturedLeft(black)) return new BitState(white, black, BigInteger.ZERO, s.whiteToMove, -1);
                if (kingAdjacentThroneCaptured(idx(r, c - 1), black, Orientation.LEFT))
                    return new BitState(white, black, BigInteger.ZERO, s.whiteToMove, -1);
                if (c > 1) {
                    int anc = idx(r, c - 2);
                    if (black.testBit(anc) || isCitadel(anc)) return new BitState(white, black, BigInteger.ZERO, s.whiteToMove, -1);
                }
            }
            if (r < N - 1 && k == idx(r + 1, c)) {
                if (kingOnThroneCapturedDown(black)) return new BitState(white, black, BigInteger.ZERO, s.whiteToMove, -1);
                if (kingAdjacentThroneCaptured(idx(r + 1, c), black, Orientation.DOWN))
                    return new BitState(white, black, BigInteger.ZERO, s.whiteToMove, -1);
                if (r < N - 2) {
                    int anc = idx(r + 2, c);
                    if (black.testBit(anc) || isCitadel(anc)) return new BitState(white, black, BigInteger.ZERO, s.whiteToMove, -1);
                }
            }
            if (r > 0 && k == idx(r - 1, c)) {
                if (kingOnThroneCapturedUp(black)) return new BitState(white, black, BigInteger.ZERO, s.whiteToMove, -1);
                if (kingAdjacentThroneCaptured(idx(r - 1, c), black, Orientation.UP))
                    return new BitState(white, black, BigInteger.ZERO, s.whiteToMove, -1);
                if (r > 1) {
                    int anc = idx(r - 2, c);
                    if (black.testBit(anc) || isCitadel(anc)) return new BitState(white, black, BigInteger.ZERO, s.whiteToMove, -1);
                }
            }
        }

        return new BitState(white, black, king, s.whiteToMove, s.outcome);
    }

    private enum Orientation { RIGHT, LEFT, UP, DOWN }

    // Cattura del Re quanndo è nel suo Castello (e5)
    private static boolean kingOnThroneCapturedRight(BigInteger black) {
        // i neri stanno in up(3,4), right(4,5), down(5,4)
        return black.testBit(idx(3,4)) && black.testBit(idx(4,5)) && black.testBit(idx(5,4));
    }

    private static boolean kingOnThroneCapturedLeft(BigInteger black) {
        // i neri stanno in up(3,4), left(4,3), down(5,4)
        return black.testBit(idx(3,4)) && black.testBit(idx(4,3)) && black.testBit(idx(5,4));
    }

    private static boolean kingOnThroneCapturedUp(BigInteger black) {
        // i neri stanno in left(4,3), up(3,4), right(4,5)
        return black.testBit(idx(4,3)) && black.testBit(idx(3,4)) && black.testBit(idx(4,5));
    }

    private static boolean kingOnThroneCapturedDown(BigInteger black) {
        // i neri sstanno in left(4,3), down(5,4), right(4,5)
        return black.testBit(idx(4,3)) && black.testBit(idx(5,4)) && black.testBit(idx(4,5));
    }

    // Cattura il Re quando è adiacente al Castello
    private static boolean kingAdjacentThroneCaptured(int kingPos, BigInteger black, Orientation o) {
        if (kingPos == idx(3, 4)) { // e4
            if (o == Orientation.RIGHT) return black.testBit(idx(2, 4)) && black.testBit(idx(3, 5));
            if (o == Orientation.LEFT) return black.testBit(idx(2, 4)) && black.testBit(idx(3, 3));
        }
        if (kingPos == idx(5, 4)) { // e6
            if (o == Orientation.RIGHT) return black.testBit(idx(5, 5)) && black.testBit(idx(6, 4));
            if (o == Orientation.LEFT) return black.testBit(idx(6, 4)) && black.testBit(idx(5, 3));
        }
        if (kingPos == idx(4, 3)) { // d5
            if (o == Orientation.UP) return black.testBit(idx(4, 2)) && black.testBit(idx(3, 3));
            if (o == Orientation.DOWN) return black.testBit(idx(4, 2)) && black.testBit(idx(5, 3));
        }
        if (kingPos == idx(4, 5)) { // f5
            if (o == Orientation.UP) return black.testBit(idx(4, 6)) && black.testBit(idx(3, 5));
            if (o == Orientation.DOWN) return black.testBit(idx(4, 6)) && black.testBit(idx(5, 5));
        }
        return false;
    }

    // ===== Utilità. Bit count e posizione del re =====
    public static int bitCount(BigInteger m) {
        int c = 0;
        for (BigInteger mm = m; mm.signum() != 0;) {
            int i = mm.getLowestSetBit();
            mm = mm.clearBit(i);
            c++;
        }
        return c;
    }
}
