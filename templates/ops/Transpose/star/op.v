// o2v_indexmap_copy — copiere indexată (plan v5 M6). Verilog-2001.
//
// Un singur modul pentru toți operatorii fără aritmetică (Transpose, Tile,
// Expand, Slice, Pad-constant, ...). Pentru fiecare element de ieșire k:
//   src = idx_rom[k]
//   out[k] = (src == NUMEL_IN) ? PAD_VAL : in0[src]
// Harta `idx_rom` e un ROM privat al operatorului (indici pe 32 de biți),
// emis de compilator. Valoarea sentinelă `NUMEL_IN` înseamnă „scrie PAD_VAL"
// (regiunile de umplere la Pad). Clasa E (copiere exactă, orice dtype W).
//
// Latență: RAM/ROM sincrone (1 ciclu). Pipeline în 3 faze per element:
//   S_IDX : prezintă idx_addr=k            -> idx_rdata valid ciclul următor
//   S_SRC : prezintă in0_addr=idx_rdata    -> in0_rdata valid ciclul următor
//   S_WR  : scrie out[k]
// (Pentru elementele de umplere, in0_addr rămâne 0; valoarea se ignoră.)

module o2v_indexmap_copy #(
    parameter W        = 32,
    parameter NUMEL    = 1,    // elemente de ieșire
    parameter NUMEL_IN = 1,    // elemente de intrare (= sentinelă pad)
    parameter HAS_PAD  = 0,
    parameter [W-1:0] PAD_VAL = 0,
    parameter AW_IN0   = 1,
    parameter AW_IDX   = 1,    // lățime adresă ROM de indici (depth=NUMEL)
    parameter AW_OUT   = 1
) (
    input  wire               clk,
    input  wire               rst_n,
    input  wire               start,
    output reg                done,
    output wire [AW_IN0-1:0]  in0_addr,
    input  wire [W-1:0]       in0_rdata,
    output wire [AW_IDX-1:0]  idx_addr,
    input  wire [31:0]        idx_rdata,
    output wire [AW_OUT-1:0]  out_addr,
    output wire [W-1:0]       out_wdata,
    output wire               out_we
);
    localparam S_IDLE = 3'd0, S_IDX = 3'd1, S_SRC = 3'd2, S_WR = 3'd3, S_DONE = 3'd4;
    reg [2:0] state;
    reg [31:0] k;

    // Indicele sursă: `idx_rdata` e valid în S_SRC (ROM sincron, adresat în
    // S_IDX). În S_SRC prezentăm `in0_addr = idx_rdata` și latch-uim `src`
    // pentru decizia de pad la scriere (S_WR).
    reg [31:0] src;
    wire [31:0] src_now = (state == S_SRC) ? idx_rdata : src;
    wire is_pad_now = HAS_PAD && (src_now == NUMEL_IN);
    wire is_pad_wr  = HAS_PAD && (src == NUMEL_IN);

    assign idx_addr = k[AW_IDX-1:0];
    assign in0_addr = is_pad_now ? {AW_IN0{1'b0}} : src_now[AW_IN0-1:0];
    assign out_addr = k[AW_OUT-1:0];
    assign out_wdata = is_pad_wr ? PAD_VAL : in0_rdata;
    assign out_we = (state == S_WR);

    wire last = (k == NUMEL - 1);

    always @(posedge clk) begin
        if (!rst_n) begin
            state <= S_IDLE; done <= 1'b0; k <= 0; src <= 0;
        end else begin
            done <= 1'b0;
            case (state)
                S_IDLE: if (start) begin k <= 0; state <= S_IDX; end
                S_IDX:  state <= S_SRC;                 // idx_rdata valid în S_SRC
                S_SRC:  begin src <= idx_rdata; state <= S_WR; end  // in0_addr=idx_rdata; in0_rdata valid în S_WR
                S_WR:   begin
                    if (last) state <= S_DONE;
                    else begin k <= k + 1; state <= S_IDX; end
                end
                S_DONE: begin done <= 1'b1; state <= S_IDLE; end
                default: state <= S_IDLE;
            endcase
        end
    end
endmodule
