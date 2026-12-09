// Harness de verificare pentru o2v_fp_add (f32). Verilog-2001.
// Citește vectors_add.txt (linii: a b y_expected, hex pe 8 cifre).
// Compară bit-exact ieșirea nucleului cu y_expected.
`timescale 1ns/1ps
module tb_fp_add;
    reg  [31:0] a, b;
    wire [31:0] y;

    o2v_fp_add #(.EXP(8), .MAN(23)) dut (.a(a), .b(b), .y(y));

    integer fd, r, errors, total, first_bad;
    reg [31:0] exp;
    reg [8*64:1] line;

    initial begin
        errors = 0; total = 0; first_bad = -1;
        fd = $fopen("vectors_add.txt", "r");
        if (fd == 0) begin $display("NU pot deschide vectors_add.txt"); $finish; end
        while (!$feof(fd)) begin
            r = $fscanf(fd, "%h %h %h\n", a, b, exp);
            if (r == 3) begin
                #1;
                total = total + 1;
                if (y !== exp) begin
                    errors = errors + 1;
                    if (first_bad == -1) begin
                        first_bad = total;
                        $display("MISMATCH #%0d a=%08h b=%08h got=%08h exp=%08h",
                                 total, a, b, y, exp);
                    end
                end
            end
        end
        $fclose(fd);
        if (errors == 0) $display("FP_ADD PASS %0d/%0d", total, total);
        else $display("FP_ADD FAIL %0d/%0d (primul la %0d)", errors, total, first_bad);
        $finish;
    end
endmodule
