// Verifică o2v_matmulinteger (secvențial, int32) față de numpy.
// VECFILE antet: "NCASES M N K A_SGN B_SGN HAS_AZP HAS_BZP", apoi pentru fiecare
// caz M*K octeți A, K*N octeți B, [a_zp], [b_zp], M*N cuvinte Y (int32).
// Dimensiuni fixate la build prin -DMDIM -DNDIM -DKDIM; flag-uri prin -DASGN etc.
// RAM sincronă: rdata valid în ciclul următor adresei.
`timescale 1ns/1ps
`ifndef MDIM
`define MDIM 3
`endif
`ifndef NDIM
`define NDIM 3
`endif
`ifndef KDIM
`define KDIM 8
`endif
`ifndef ASGN
`define ASGN 0
`endif
`ifndef BSGN
`define BSGN 0
`endif
`ifndef HASAZP
`define HASAZP 1
`endif
`ifndef HASBZP
`define HASBZP 1
`endif
`ifndef VECFILE
`define VECFILE "mmint.txt"
`endif
module tb_mmint;
    localparam M = `MDIM, N = `NDIM, K = `KDIM;
    localparam NA = M*K, NB = K*N, NY = M*N;
    localparam AW = 16, W_OUT = 32;

    reg clk, rst_n, start;
    wire done;
    wire [AW-1:0] a_addr, b_addr, azp_addr, bzp_addr, o_addr;
    wire [W_OUT-1:0] o_wdata;
    wire o_we;
    reg  [7:0] a_rdata, b_rdata, azp_rdata, bzp_rdata;

    reg [7:0]      ramA [0:NA-1];
    reg [7:0]      ramB [0:NB-1];
    reg [7:0]      azp_v, bzp_v;
    reg [W_OUT-1:0] refY [0:NY-1];
    reg [W_OUT-1:0] gotY [0:NY-1];

    always @(posedge clk) begin
        a_rdata   <= ramA[a_addr];
        b_rdata   <= ramB[b_addr];
        azp_rdata <= azp_v;
        bzp_rdata <= bzp_v;
    end

    o2v_matmulinteger #(.M(M), .N(N), .K(K), .A_SGN(`ASGN), .B_SGN(`BSGN),
        .HAS_AZP(`HASAZP), .HAS_BZP(`HASBZP), .W_A(8), .W_B(8), .W_OUT(W_OUT),
        .AW_IN0(AW), .AW_IN1(AW), .AW_IN2(AW), .AW_IN3(AW), .AW_OUT(AW),
        .NUMEL(NY)) dut (
        .clk(clk), .rst_n(rst_n), .start(start), .done(done),
        .in0_addr(a_addr), .in0_rdata(a_rdata),
        .in1_addr(b_addr), .in1_rdata(b_rdata),
        .in2_addr(azp_addr), .in2_rdata(azp_rdata),
        .in3_addr(bzp_addr), .in3_rdata(bzp_rdata),
        .out_addr(o_addr), .out_wdata(o_wdata), .out_we(o_we));

    always @(posedge clk) if (o_we) gotY[o_addr] <= o_wdata;
    always #5 clk = ~clk;

    integer fd, r, c, idx, i;
    integer ncases, mm, nn, kk, asf, bsf, hazf, hbzf;
    integer errors, total, first_bad;
    reg [63:0] word;

    initial begin
        clk = 0; rst_n = 0; start = 0;
        errors = 0; total = 0; first_bad = -1;
        fd = $fopen(`VECFILE, "r");
        if (fd == 0) begin $display("nu pot deschide %s", `VECFILE); $finish; end
        r = $fscanf(fd, "%d %d %d %d %d %d %d %d\n",
                    ncases, mm, nn, kk, asf, bsf, hazf, hbzf);
        if (mm != M || nn != N || kk != K) begin
            $display("DIM mismatch %0dx%0dx%0d vs %0dx%0dx%0d", mm, nn, kk, M, N, K);
            $finish;
        end
        @(negedge clk); rst_n <= 1'b1; @(negedge clk);

        for (c = 0; c < ncases; c = c + 1) begin
            for (idx = 0; idx < NA; idx = idx + 1) begin
                r = $fscanf(fd, "%h\n", word); ramA[idx] = word[7:0];
            end
            for (idx = 0; idx < NB; idx = idx + 1) begin
                r = $fscanf(fd, "%h\n", word); ramB[idx] = word[7:0];
            end
            azp_v = 8'd0; bzp_v = 8'd0;
            if (`HASAZP) begin r = $fscanf(fd, "%h\n", word); azp_v = word[7:0]; end
            if (`HASBZP) begin r = $fscanf(fd, "%h\n", word); bzp_v = word[7:0]; end
            for (idx = 0; idx < NY; idx = idx + 1) begin
                r = $fscanf(fd, "%h\n", word); refY[idx] = word[W_OUT-1:0];
                gotY[idx] = {W_OUT{1'bx}};
            end

            @(negedge clk); start <= 1'b1;
            @(negedge clk); start <= 1'b0;
            i = 0;
            while (!done && i < 100000) begin @(negedge clk); i = i + 1; end
            @(negedge clk);

            for (idx = 0; idx < NY; idx = idx + 1) begin
                total = total + 1;
                if (gotY[idx] !== refY[idx]) begin
                    errors = errors + 1;
                    if (first_bad == -1) begin
                        first_bad = total;
                        $display("MISMATCH caz %0d out %0d got=%h exp=%h",
                                 c, idx, gotY[idx], refY[idx]);
                    end
                end
            end
        end
        $fclose(fd);
        if (errors == 0) $display("MMINT PASS %0d/%0d (cazuri %0d)", total, total, ncases);
        else $display("MMINT FAIL %0d/%0d (primul la %0d)", errors, total, first_bad);
        $finish;
    end
endmodule
