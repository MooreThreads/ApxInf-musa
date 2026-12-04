
    .text
    .protected  gate_tail64
    .globl  gate_tail64
    .p2align    8
    .type   gate_tail64,@function
gate_tail64:







    ; init stage
[N--D--s]    MOV.LD.LM.B32 R17, LM4
[N--D--s]    MOV.LD.LM.B32 R18, LM5
[N--D--o]    MOV.LD.LM.B32 R0, LM6
[NswD---]    BIT.ROT.LSL SL3, C59, R17
[NwsD---]    BIT.ROT.LSL SL2, C80, R18
[NswD---] INT.ADD SL2.s32, SL2.s32, SL2.s32
[N-wD---] CTRL.NOP
[N--D---] FOP.MOV R32, C0
[N--D---] FOP.MOV R192, C0
[N--D---] FOP.MOV R33, C0
[N--D---] FOP.MOV R193, C0
[NswD---]    INT.ADD R13.s32, SH56.s32, C0.s32
[NwsD---]    BIT.AND.LSL R19, C50, C50, AR0
[NswD---]    BIT.ROT.LSR R20, C45, AR0
[NwsD---]    BIT.ROT.LSL R21, C79, SH31
[N--D---] FOP.MOV R34, C0
[N--D---] FOP.MOV R194, C0
[N--D---] FOP.MOV R35, C0
[N--D---] FOP.MOV R195, C0
[NswD---]   BIT.AND.LSL R22, C80, C50, AR0
[NwsD---]   BIT.ROT.LSR R23, C45, AR0
[NswD---]   BIT.ROT.LSL R24, C79, SH32
[NwsD---]   BIT.ROT.LSL R12, C79, SH32
[N--D---] FOP.MOV R36, C0
[N--D---] FOP.MOV R196, C0
[N--D---] FOP.MOV R37, C0
[N--D---] FOP.MOV R197, C0
[NswD---]       INT.ADD R3.s32, SL2.s32, R20.s32
[NwsD---]       INT.MADD R3.s32, SH31.s32, R19.s32, R3.s32
[N--D---] FOP.MOV R38, C0
[N--D---] FOP.MOV R198, C0
[N--D---] FOP.MOV R39, C0
[N--D---] FOP.MOV R199, C0
[NswD---]       INT.MADD R3.s32, SH38.s32, R3.s32, R0.s32
[NwsD---]       BIT.ROT.LSL R3, C33, R3
[N--D---] FOP.MOV R40, C0
[N--D---] FOP.MOV R200, C0
[N--D---] FOP.MOV R41, C0
[N--D---] FOP.MOV R201, C0
[NswD---]       INT.MADD R4.s32, SH32.s32, R22.s32, R23.s32
[NwsD---]       INT.ADD  R4.s32, SL3.s32, R4.s32
[NswD---]       INT.MADD R4.s32, SH39.s32, R4.s32, R0.s32
[NwsD---]       BIT.ROT.LSL R4, C33, R4
[NswD---]       INT.ADD R5.s32, R24.s32, R4.s32
[N--D---] FOP.MOV R42, C0
[N--D---] FOP.MOV R202, C0
[N--D---] FOP.MOV R43, C0
[N--D---] FOP.MOV R203, C0
[N--D---] FOP.MOV R44, C0
[N--D---] FOP.MOV R204, C0
[N--D---] FOP.MOV R45, C0
[N--D---] FOP.MOV R205, C0
[NwsD---]       INT.ADD R6.s32, R24.s32, R5.s32
[NswD---]       INT.ADD R7.s32, R24.s32, R6.s32
[NwsD---]       INT.ADD R68.s32, SH30.s32, C46.neg.s32
[NswD---]       INT.ADD R105.s32, SH30.s32, C39.neg.s32
[NwsD---]       INT.ADD R106.s32, SH30.s32, C48.neg.s32
[NswD---]       FOP.MOV R1, R23
[NwsD---]       INT.BYP.TL p0, R1.s32, SH30.s32
[NswD---]       INT.BYP.MOVC.PRB R4.s32, R4.s32, SH10.s32, p0
[NwsD---]       INT.BYP.TL p0, R1.s32, R68.s32
[NswD---]       INT.BYP.MOVC.PRB R5.s32, R5.s32, SH10.s32, p0
[NwsD---]       INT.BYP.TL p0, R1.s32, R105.s32
[NswD---]       INT.BYP.MOVC.PRB R6.s32, R6.s32, SH10.s32, p0
[NwsD---]       INT.BYP.TL p0, R1.s32, R106.s32
[NswD---]       INT.BYP.MOVC.PRB R7.s32, R7.s32, SH10.s32, p0
[NwsD---]       INT.ADD R1.s32, R1.s32, SH53.s32
[N--D---] FOP.MOV R46, C0
[N--D---] FOP.MOV R206, C0
[N--D---] FOP.MOV R47, C0
[N--D---] FOP.MOV R207, C0
[NswD---] BIT.ROT.LSL R234, C80, SH31
[NwsD---] BIT.ROT.LSL R234, C33, R234
[NwsD---] INT.ADD R234.s32, R3.s32, R234.s32
[N-wD---] CTRL.NOP
[NwwDs--]       DMA.LD.B128 R[85:88], SH[4:5], R3, _, _, _, _,  SH[4:6]
[NwwDs--]       DMA.LD.B128 R[224:227], SH[4:5], R234, _, _, _, _,  SH[4:6]
[NwsD---] BIT.ROT.LSR R156, C39, R4
[NswD---] BIT.ROT.LSL R156, C79, R156
[NwsD---] BIT.LUT.AND R159, R4, SH70
[NswD---] BIT.ROT.LSR R159, C45, R159
[NwsD---] INT.ADD R156.s32, R156.s32, R159.s32
[NswD---] BIT.ROT.LSL R159, SH71, SL3
[NwsD---] INT.ADD R156.s32, R156.s32, R159.s32
[NswD---] BIT.LUT.AND R157, R4, SH66
[NwsD---] BIT.ROT.LSR R158, SH69, R4
[NswD---] BIT.ROT.LSL R158, C39, R158
[NwsD---] INT.ADD R157.s32, R157.s32, R158.s32
[N-wDs--] DMA.LD.B128 R[160:163], SH[8:9], R156, _, _, _, _, SH[8:10]
[N-wDs--] DMA.LD.B512 R[164:179], SH[20:21], R157, _, _, _, _, SH[20:22]
[N--D---] FOP.MOV R48, C0
[N--D---] FOP.MOV R208, C0
[N--D---] FOP.MOV R49, C0
[N--D---] FOP.MOV R209, C0
[NswD---]       BIT.AND.LSR R28, C33, C50, AR0
[NwsD---]       BIT.ROT.LSL R28, C33, R28
[NswD---]       BIT.ROT.LSR R25, C79, AR0
[NwsD---]       INT.ADD R28.s32, R28.s32, R25.s32
[NswD---]       BIT.ROT.LSL R28, C46, R28
[N--D---] FOP.MOV R50, C0
[N--D---] FOP.MOV R210, C0
[N--D---] FOP.MOV R51, C0
[N--D---] FOP.MOV R211, C0
[NwsD---]       BIT.AND.LSL R29, C59, C33, AR0
[N--D---] FOP.MOV R52, C0
[N--D---] FOP.MOV R212, C0
[N--D---] FOP.MOV R53, C0
[N--D---] FOP.MOV R213, C0
[NswD---]       BIT.AND.LSR R31, C45, SH55, AR0
[NwsD---]       BIT.ROT.LSL R31, C50, R31
[N--D---] FOP.MOV R54, C0
[N--D---] FOP.MOV R214, C0
[N--D---] FOP.MOV R55, C0
[N--D---] FOP.MOV R215, C0
[NswD---]       INT.ADD R8.s32, R28.s32, R29.s32
[NwsD---]       INT.ADD R8.s32, R8.s32, R31.s32
[NswD---]       BIT.ROT.LSR R8, C33, R8
[N--D---] FOP.MOV R56, C0
[N--D---] FOP.MOV R216, C0
[N--D---] FOP.MOV R57, C0
[N--D---] FOP.MOV R217, C0
[NwsD---]       BIT.ROT.LSR R26, C79, AR0
[NswD---]       BIT.ROT.LSL R26, SH52, R26
[NwsD---]       BIT.AND.LSL R27, SH51, C50, AR0
[N--D---] FOP.MOV R58, C0
[N--D---] FOP.MOV R218, C0
[N--D---] FOP.MOV R59, C0
[N--D---] FOP.MOV R219, C0
[NswD---]       BIT.AND.LSR R31, C45, SH55, AR0
[NwsD---]       BIT.ROT.LSL R31, C61, R31
[NswD---]       INT.ADD R9.s32, R26.s32, R27.s32
[NwsD---]       INT.ADD R9.s32, R9.s32, R31.s32
[NswD---]       BIT.ROT.LSR R9, C33, R9
[N--D---] FOP.MOV R60, C0
[N--D---] FOP.MOV R220, C0
[N--D---] FOP.MOV R61, C0
[N--D---] FOP.MOV R221, C0
[NwsD---]       BIT.ROT.LSR R10, C0, AR0
[NswD---]       BIT.ROT.LSL R11, C0, AR0
[NwsD---]       INT.ADD SL1.s32, SH30.s32, SH53.neg.s32
[N--Dw--] FOP.MOV R62, C0
[N--Dw--] FOP.MOV R222, C0
[N-sD---] FOP.MOV R63, C0
[N-sD---] FOP.MOV R223, C0





[N-wD-s-]       LDMA.WR.B128.BST1 R[85:88], R8, X4, 128 , BURST_STRIDE=16
[N-wD-s-]       LDMA.WR.B128.BST1 R[224:227], R8, X4, 10368 , BURST_STRIDE=16
[N-wDw--] CTRL.NOP
[NswD---] FOP.MOV I0, SH65
[NwsD---] BIT.LUT.AND R180, R160, I0
[NswD---] BIT.LSL.AND R181, R160, C61, I0
[NwsD---] MOV.S8888_TO_F32.BST4 R[182:185], R180
[Ns-D---] MOV.S8888_TO_F32.BST4 R[186:189], R181
[NwsD---] BIT.LUT.AND R190, R164, SH67
[NwsD---] FOP.MUL R89.h.bf16, R182, R190
[NwsD---] BIT.LUT.AND R190, R165, SH67
[NwsD---] FOP.MUL R90.h.bf16, R183, R190
[NwsD---] BIT.LUT.AND R190, R166, SH67
[NwsD---] FOP.MUL R91.h.bf16, R184, R190
[NwsD---] BIT.LUT.AND R190, R167, SH67
[NwsD---] FOP.MUL R92.h.bf16, R185, R190
[NwsD---] BIT.ROT.LSL R190, C39, R164
[NwsD---] FOP.MUL R89.l.bf16, R186, R190
[NwsD---] BIT.ROT.LSL R190, C39, R165
[NwsD---] FOP.MUL R90.l.bf16, R187, R190
[NwsD---] BIT.ROT.LSL R190, C39, R166
[NwsD---] FOP.MUL R91.l.bf16, R188, R190
[NwsD---] BIT.ROT.LSL R190, C39, R167
[NwsD---] FOP.MUL R92.l.bf16, R189, R190
[NwsD---] BIT.LUT.AND R180, R161, I0
[NswD---] BIT.LSL.AND R181, R161, C61, I0
[NwsD---] MOV.S8888_TO_F32.BST4 R[182:185], R180
[Ns-D---] MOV.S8888_TO_F32.BST4 R[186:189], R181
[NwsD---] BIT.LUT.AND R190, R168, SH67
[NwsD---] FOP.MUL R93.h.bf16, R182, R190
[NwsD---] BIT.LUT.AND R190, R169, SH67
[NwsD---] FOP.MUL R94.h.bf16, R183, R190
[NwsD---] BIT.LUT.AND R190, R170, SH67
[NwsD---] FOP.MUL R95.h.bf16, R184, R190
[NwsD---] BIT.LUT.AND R190, R171, SH67
[NwsD---] FOP.MUL R96.h.bf16, R185, R190
[NwsD---] BIT.ROT.LSL R190, C39, R168
[NwsD---] FOP.MUL R93.l.bf16, R186, R190
[NwsD---] BIT.ROT.LSL R190, C39, R169
[NwsD---] FOP.MUL R94.l.bf16, R187, R190
[NwsD---] BIT.ROT.LSL R190, C39, R170
[NwsD---] FOP.MUL R95.l.bf16, R188, R190
[NwsD---] BIT.ROT.LSL R190, C39, R171
[NwsD---] FOP.MUL R96.l.bf16, R189, R190
[NwsD---] BIT.LUT.AND R180, R162, I0
[NswD---] BIT.LSL.AND R181, R162, C61, I0
[NwsD---] MOV.S8888_TO_F32.BST4 R[182:185], R180
[Ns-D---] MOV.S8888_TO_F32.BST4 R[186:189], R181
[NwsD---] BIT.LUT.AND R190, R172, SH67
[NwsD---] FOP.MUL R97.h.bf16, R182, R190
[NwsD---] BIT.LUT.AND R190, R173, SH67
[NwsD---] FOP.MUL R98.h.bf16, R183, R190
[NwsD---] BIT.LUT.AND R190, R174, SH67
[NwsD---] FOP.MUL R99.h.bf16, R184, R190
[NwsD---] BIT.LUT.AND R190, R175, SH67
[NwsD---] FOP.MUL R100.h.bf16, R185, R190
[NwsD---] BIT.ROT.LSL R190, C39, R172
[NwsD---] FOP.MUL R97.l.bf16, R186, R190
[NwsD---] BIT.ROT.LSL R190, C39, R173
[NwsD---] FOP.MUL R98.l.bf16, R187, R190
[NwsD---] BIT.ROT.LSL R190, C39, R174
[NwsD---] FOP.MUL R99.l.bf16, R188, R190
[NwsD---] BIT.ROT.LSL R190, C39, R175
[NwsD---] FOP.MUL R100.l.bf16, R189, R190
[NwsD---] BIT.LUT.AND R180, R163, I0
[NswD---] BIT.LSL.AND R181, R163, C61, I0
[NwsD---] MOV.S8888_TO_F32.BST4 R[182:185], R180
[Ns-D---] MOV.S8888_TO_F32.BST4 R[186:189], R181
[NwsD---] BIT.LUT.AND R190, R176, SH67
[NwsD---] FOP.MUL R101.h.bf16, R182, R190
[NwsD---] BIT.LUT.AND R190, R177, SH67
[NwsD---] FOP.MUL R102.h.bf16, R183, R190
[NwsD---] BIT.LUT.AND R190, R178, SH67
[NwsD---] FOP.MUL R103.h.bf16, R184, R190
[NwsD---] BIT.LUT.AND R190, R179, SH67
[NwsD---] FOP.MUL R104.h.bf16, R185, R190
[NwsD---] BIT.ROT.LSL R190, C39, R176
[NwsD---] FOP.MUL R101.l.bf16, R186, R190
[NwsD---] BIT.ROT.LSL R190, C39, R177
[NwsD---] FOP.MUL R102.l.bf16, R187, R190
[NwsD---] BIT.ROT.LSL R190, C39, R178
[NwsD---] FOP.MUL R103.l.bf16, R188, R190
[NwsD---] BIT.ROT.LSL R190, C39, R179
[NwsD---] FOP.MUL R104.l.bf16, R189, R190
[N--D-s-]       LDMA.WR.B128.BST1 R[89:92], R9, X4, 2176 , BURST_STRIDE=16
[N--D-s-]       LDMA.WR.B128.BST1 R[93:96], R9, X4, 2192 , BURST_STRIDE=16
[N--D-s-]       LDMA.WR.B128.BST1 R[97:100], R9, X4, 2688 , BURST_STRIDE=16
[N--D-s-]       LDMA.WR.B128.BST1 R[101:104], R9, X4, 2704 , BURST_STRIDE=16
[N-wD---]       INT.ADD R3.s32, R13.s32, R3.s32
[N--D---]       INT.ADD R4.s32, R12.s32, R4.s32
[N--D---]       INT.ADD R5.s32, R12.s32, R5.s32
[N--D---]       INT.ADD R6.s32, R12.s32, R6.s32
[N-sD-w-]       INT.ADD R7.s32, R12.s32, R7.s32
[NswD---]       INT.BYP.TL p0, R1.s32, SH30.s32
[NwsD---]       INT.BYP.MOVC.PRB R4.s32, R4.s32, SH10.s32, p0
[NswD---]       INT.BYP.TL p0, R1.s32, R68.s32
[NwsD---]       INT.BYP.MOVC.PRB R5.s32, R5.s32, SH10.s32, p0
[NswD---]       INT.BYP.TL p0, R1.s32, R105.s32
[NwsD---]       INT.BYP.MOVC.PRB R6.s32, R6.s32, SH10.s32, p0
[NswD---]       INT.BYP.TL p0, R1.s32, R106.s32
[NwsD---]       INT.BYP.MOVC.PRB R7.s32, R7.s32, SH10.s32, p0
[NswD---]       INT.ADD R1.s32, R1.s32, SH53.s32
[NwwD-s-]       LDMA.RD.B32.BST2  R[64:65], R10, X4, 128, BURST_STRIDE=512
[NwwD-s-]       LDMA.RD.B32.BST2  R[228:229], R10, X4, 10368, BURST_STRIDE=512
[N--D-s-]       LDMA.RD.B32.BST4  R[69:72], R11, X4, 2176, BURST_STRIDE=512
[N--D-o-]       LDMA.RD.B32.BST4  R[73:76], R11, X4, 4224, BURST_STRIDE=512
[NswD--w]       INT.BYP.TG p0, SL1.s32, C0.s32
[Nw-D---]       CTRL.BR.ALLP0F LAST_LOOP


MAIN_LOOP:

[NswD---] BIT.ROT.LSL R234, C80, SH31
[NwsD---] BIT.ROT.LSL R234, C33, R234
[NwsD---] INT.ADD R234.s32, R3.s32, R234.s32
[N-wD---] CTRL.NOP
[NwwDs--]       DMA.LD.B128 R[85:88], SH[4:5], R3, _, _, _, _,  SH[4:6]
[NwwDs--]       DMA.LD.B128 R[224:227], SH[4:5], R234, _, _, _, _,  SH[4:6]
[NwsD---] BIT.ROT.LSR R156, C39, R4
[NswD---] BIT.ROT.LSL R156, C79, R156
[NwsD---] BIT.LUT.AND R159, R4, SH70
[NswD---] BIT.ROT.LSR R159, C45, R159
[NwsD---] INT.ADD R156.s32, R156.s32, R159.s32
[NswD---] BIT.ROT.LSL R159, SH71, SL3
[NwsD---] INT.ADD R156.s32, R156.s32, R159.s32
[NswD---] BIT.LUT.AND R157, R4, SH66
[NwsD---] BIT.ROT.LSR R158, SH69, R4
[NswD---] BIT.ROT.LSL R158, C39, R158
[NwsD---] INT.ADD R157.s32, R157.s32, R158.s32
[N-wDs--] DMA.LD.B128 R[160:163], SH[8:9], R156, _, _, _, _, SH[8:10]
[N-wDs--] DMA.LD.B512 R[164:179], SH[20:21], R157, _, _, _, _, SH[20:22]
[N-wD---] MMA.323216 R32[4:2][2:1].f32, R64[2:1][1:1].bf16.row, R69[1:1][2:1].bf16.row, R32[4:2][2:1].f32
[N-wD---] MMA.323216 R192[4:2][2:1].f32, R228[2:1][1:1].bf16.row, R69[1:1][2:1].bf16.row, R192[4:2][2:1].f32
[N--D---] MMA.323216 R40[4:2][2:1].f32, R64[2:1][1:1].bf16.row, R71[1:1][2:1].bf16.row, R40[4:2][2:1].f32
[N--D---] MMA.323216 R200[4:2][2:1].f32, R228[2:1][1:1].bf16.row, R71[1:1][2:1].bf16.row, R200[4:2][2:1].f32
[NwwD--s]       LDMA.RD.B32.BST2  R[66:67], R10, X4, 1152, BURST_STRIDE=512
[NwwD--s]       LDMA.RD.B32.BST2  R[230:231], R10, X4, 11392, BURST_STRIDE=512
[N--D--s]       LDMA.RD.B32.BST4  R[77:80], R11, X4, 6272, BURST_STRIDE=512
[N--D--s]       LDMA.RD.B32.BST4  R[81:84], R11, X4, 8320, BURST_STRIDE=512
[N--D---] MMA.323216 R48[4:2][2:1].f32, R64[2:1][1:1].bf16.row, R73[1:1][2:1].bf16.row, R48[4:2][2:1].f32
[N--D---] MMA.323216 R208[4:2][2:1].f32, R228[2:1][1:1].bf16.row, R73[1:1][2:1].bf16.row, R208[4:2][2:1].f32
[Ns-Dw-w] MMA.323216 R56[4:2][2:1].f32, R64[2:1][1:1].bf16.row, R75[1:1][2:1].bf16.row, R56[4:2][2:1].f32
[Ns-Dw-w] MMA.323216 R216[4:2][2:1].f32, R228[2:1][1:1].bf16.row, R75[1:1][2:1].bf16.row, R216[4:2][2:1].f32
[N-wD-s-]       LDMA.WR.B128.BST1 R[85:88], R8, X4, 128 , BURST_STRIDE=16
[N-wD-s-]       LDMA.WR.B128.BST1 R[224:227], R8, X4, 10368 , BURST_STRIDE=16
[N-wDw--] CTRL.NOP
[NswD---] FOP.MOV I0, SH65
[NwsD---] BIT.LUT.AND R180, R160, I0
[NswD---] BIT.LSL.AND R181, R160, C61, I0
[NwsD---] MOV.S8888_TO_F32.BST4 R[182:185], R180
[Ns-D---] MOV.S8888_TO_F32.BST4 R[186:189], R181
[NwsD---] BIT.LUT.AND R190, R164, SH67
[NwsD---] FOP.MUL R89.h.bf16, R182, R190
[NwsD---] BIT.LUT.AND R190, R165, SH67
[NwsD---] FOP.MUL R90.h.bf16, R183, R190
[NwsD---] BIT.LUT.AND R190, R166, SH67
[NwsD---] FOP.MUL R91.h.bf16, R184, R190
[NwsD---] BIT.LUT.AND R190, R167, SH67
[NwsD---] FOP.MUL R92.h.bf16, R185, R190
[NwsD---] BIT.ROT.LSL R190, C39, R164
[NwsD---] FOP.MUL R89.l.bf16, R186, R190
[NwsD---] BIT.ROT.LSL R190, C39, R165
[NwsD---] FOP.MUL R90.l.bf16, R187, R190
[NwsD---] BIT.ROT.LSL R190, C39, R166
[NwsD---] FOP.MUL R91.l.bf16, R188, R190
[NwsD---] BIT.ROT.LSL R190, C39, R167
[NwsD---] FOP.MUL R92.l.bf16, R189, R190
[NwsD---] BIT.LUT.AND R180, R161, I0
[NswD---] BIT.LSL.AND R181, R161, C61, I0
[NwsD---] MOV.S8888_TO_F32.BST4 R[182:185], R180
[Ns-D---] MOV.S8888_TO_F32.BST4 R[186:189], R181
[NwsD---] BIT.LUT.AND R190, R168, SH67
[NwsD---] FOP.MUL R93.h.bf16, R182, R190
[NwsD---] BIT.LUT.AND R190, R169, SH67
[NwsD---] FOP.MUL R94.h.bf16, R183, R190
[NwsD---] BIT.LUT.AND R190, R170, SH67
[NwsD---] FOP.MUL R95.h.bf16, R184, R190
[NwsD---] BIT.LUT.AND R190, R171, SH67
[NwsD---] FOP.MUL R96.h.bf16, R185, R190
[NwsD---] BIT.ROT.LSL R190, C39, R168
[NwsD---] FOP.MUL R93.l.bf16, R186, R190
[NwsD---] BIT.ROT.LSL R190, C39, R169
[NwsD---] FOP.MUL R94.l.bf16, R187, R190
[NwsD---] BIT.ROT.LSL R190, C39, R170
[NwsD---] FOP.MUL R95.l.bf16, R188, R190
[NwsD---] BIT.ROT.LSL R190, C39, R171
[NwsD---] FOP.MUL R96.l.bf16, R189, R190
[NwsD---] BIT.LUT.AND R180, R162, I0
[NswD---] BIT.LSL.AND R181, R162, C61, I0
[NwsD---] MOV.S8888_TO_F32.BST4 R[182:185], R180
[Ns-D---] MOV.S8888_TO_F32.BST4 R[186:189], R181
[NwsD---] BIT.LUT.AND R190, R172, SH67
[NwsD---] FOP.MUL R97.h.bf16, R182, R190
[NwsD---] BIT.LUT.AND R190, R173, SH67
[NwsD---] FOP.MUL R98.h.bf16, R183, R190
[NwsD---] BIT.LUT.AND R190, R174, SH67
[NwsD---] FOP.MUL R99.h.bf16, R184, R190
[NwsD---] BIT.LUT.AND R190, R175, SH67
[NwsD---] FOP.MUL R100.h.bf16, R185, R190
[NwsD---] BIT.ROT.LSL R190, C39, R172
[NwsD---] FOP.MUL R97.l.bf16, R186, R190
[NwsD---] BIT.ROT.LSL R190, C39, R173
[NwsD---] FOP.MUL R98.l.bf16, R187, R190
[NwsD---] BIT.ROT.LSL R190, C39, R174
[NwsD---] FOP.MUL R99.l.bf16, R188, R190
[NwsD---] BIT.ROT.LSL R190, C39, R175
[NwsD---] FOP.MUL R100.l.bf16, R189, R190
[NwsD---] BIT.LUT.AND R180, R163, I0
[NswD---] BIT.LSL.AND R181, R163, C61, I0
[NwsD---] MOV.S8888_TO_F32.BST4 R[182:185], R180
[Ns-D---] MOV.S8888_TO_F32.BST4 R[186:189], R181
[NwsD---] BIT.LUT.AND R190, R176, SH67
[NwsD---] FOP.MUL R101.h.bf16, R182, R190
[NwsD---] BIT.LUT.AND R190, R177, SH67
[NwsD---] FOP.MUL R102.h.bf16, R183, R190
[NwsD---] BIT.LUT.AND R190, R178, SH67
[NwsD---] FOP.MUL R103.h.bf16, R184, R190
[NwsD---] BIT.LUT.AND R190, R179, SH67
[NwsD---] FOP.MUL R104.h.bf16, R185, R190
[NwsD---] BIT.ROT.LSL R190, C39, R176
[NwsD---] FOP.MUL R101.l.bf16, R186, R190
[NwsD---] BIT.ROT.LSL R190, C39, R177
[NwsD---] FOP.MUL R102.l.bf16, R187, R190
[NwsD---] BIT.ROT.LSL R190, C39, R178
[NwsD---] FOP.MUL R103.l.bf16, R188, R190
[NwsD---] BIT.ROT.LSL R190, C39, R179
[NwsD---] FOP.MUL R104.l.bf16, R189, R190
[N--D-s-]       LDMA.WR.B128.BST1 R[89:92], R9, X4, 2176 , BURST_STRIDE=16
[N--D-s-]       LDMA.WR.B128.BST1 R[93:96], R9, X4, 2192 , BURST_STRIDE=16
[N--D-s-]       LDMA.WR.B128.BST1 R[97:100], R9, X4, 2688 , BURST_STRIDE=16
[N--D-s-]       LDMA.WR.B128.BST1 R[101:104], R9, X4, 2704 , BURST_STRIDE=16
[N--D---]       INT.ADD R3.s32, R13.s32, R3.s32
[N--D---]       INT.ADD R4.s32, R12.s32, R4.s32
[N--D---]       INT.ADD R5.s32, R12.s32, R5.s32
[N--D---]       INT.ADD R6.s32, R12.s32, R6.s32
[N-sD---]       INT.ADD R7.s32, R12.s32, R7.s32
[N--D---] MMA.323216 R32[4:2][2:1].f32, R66[2:1][1:1].bf16.row, R77[1:1][2:1].bf16.row, R32[4:2][2:1].f32
[N--D---] MMA.323216 R192[4:2][2:1].f32, R230[2:1][1:1].bf16.row, R77[1:1][2:1].bf16.row, R192[4:2][2:1].f32
[NswD---]       INT.BYP.TL p0, R1.s32, SH30.s32
[NwsD---]       INT.BYP.MOVC.PRB R4.s32, R4.s32, SH10.s32, p0
[NswD---]       INT.BYP.TL p0, R1.s32, R68.s32
[NwsD---]       INT.BYP.MOVC.PRB R5.s32, R5.s32, SH10.s32, p0
[NswD---]       INT.BYP.TL p0, R1.s32, R105.s32
[NwsD---]       INT.BYP.MOVC.PRB R6.s32, R6.s32, SH10.s32, p0
[NswD---]       INT.BYP.TL p0, R1.s32, R106.s32
[NwsD---]       INT.BYP.MOVC.PRB R7.s32, R7.s32, SH10.s32, p0
[NswD---]       INT.ADD R1.s32, R1.s32, SH53.s32
[N--D---] MMA.323216 R40[4:2][2:1].f32, R66[2:1][1:1].bf16.row, R79[1:1][2:1].bf16.row, R40[4:2][2:1].f32
[N--D---] MMA.323216 R200[4:2][2:1].f32, R230[2:1][1:1].bf16.row, R79[1:1][2:1].bf16.row, R200[4:2][2:1].f32
[NwwD--s]       LDMA.RD.B32.BST2  R[64:65], R10, X4, 128, BURST_STRIDE=512
[NwwD--s]       LDMA.RD.B32.BST2  R[228:229], R10, X4, 10368, BURST_STRIDE=512
[N--D--s]       LDMA.RD.B32.BST4  R[69:72], R11, X4, 2176, BURST_STRIDE=512
[N--D--s]       LDMA.RD.B32.BST4  R[73:76], R11, X4, 4224, BURST_STRIDE=512
[N--D-w-] MMA.323216 R48[4:2][2:1].f32, R66[2:1][1:1].bf16.row, R81[1:1][2:1].bf16.row, R48[4:2][2:1].f32
[N--D-w-] MMA.323216 R208[4:2][2:1].f32, R230[2:1][1:1].bf16.row, R81[1:1][2:1].bf16.row, R208[4:2][2:1].f32
[N-sD--w] MMA.323216 R56[4:2][2:1].f32, R66[2:1][1:1].bf16.row, R83[1:1][2:1].bf16.row, R56[4:2][2:1].f32
[N-sD--w] MMA.323216 R216[4:2][2:1].f32, R230[2:1][1:1].bf16.row, R83[1:1][2:1].bf16.row, R216[4:2][2:1].f32
[Ns-D---]    INT.ADD SL1.s32, SL1.s32, SH53.neg.s32
[NwsD---]    INT.BYP.TG p0, SL1.s32, C0.s32
[N-wD---]    CTRL.BR.ANYP0T MAIN_LOOP


LAST_LOOP:
[N-wD---] MMA.323216 R32[4:2][2:1].f32, R64[2:1][1:1].bf16.row, R69[1:1][2:1].bf16.row, R32[4:2][2:1].f32
[N-wD---] MMA.323216 R192[4:2][2:1].f32, R228[2:1][1:1].bf16.row, R69[1:1][2:1].bf16.row, R192[4:2][2:1].f32
[NswD---]       BIT.ROT.LSR R26, C79, AR0
[NwsD---]       BIT.ROT.LSL R26, C45, R26
[NswD---]       BIT.AND.LSR R3, C50, C78, AR0
[NwsD---]       INT.ADD R26.s32, R3.s32, R26.s32
[NswD---]       INT.ADD R26.s32, SL2.s32, R26.s32
[NwsD---]       BIT.AND.LSR R27, C80, SH55, AR0
[N--D---] MMA.323216 R40[4:2][2:1].f32, R64[2:1][1:1].bf16.row, R71[1:1][2:1].bf16.row, R40[4:2][2:1].f32
[N--D---] MMA.323216 R200[4:2][2:1].f32, R228[2:1][1:1].bf16.row, R71[1:1][2:1].bf16.row, R200[4:2][2:1].f32
[N-wD--s]       LDMA.RD.B32.BST2  R[66:67], R10, X4, 1152, BURST_STRIDE=512
[N-wD--s]       LDMA.RD.B32.BST2  R[230:231], R10, X4, 11392, BURST_STRIDE=512
[N--D--s]       LDMA.RD.B32.BST4  R[77:80], R11, X4, 6272, BURST_STRIDE=512
[N--D--s]       LDMA.RD.B32.BST4  R[81:84], R11, X4, 8320, BURST_STRIDE=512
[N--D---] MMA.323216 R48[4:2][2:1].f32, R64[2:1][1:1].bf16.row, R73[1:1][2:1].bf16.row, R48[4:2][2:1].f32
[N--D---] MMA.323216 R208[4:2][2:1].f32, R228[2:1][1:1].bf16.row, R73[1:1][2:1].bf16.row, R208[4:2][2:1].f32
[NswD---]       BIT.ROT.LSL R27, C50, R27
[NwsD---]       BIT.LUT.AND R3, C59, AR0
[NswD---]       INT.ADD R27.s32, R3.s32, R27.s32
[NwsD---]       INT.ADD R27.s32, SL3.s32, R27.s32
[Ns-D--w] MMA.323216 R56[4:2][2:1].f32, R64[2:1][1:1].bf16.row, R75[1:1][2:1].bf16.row, R56[4:2][2:1].f32
[Ns-D--w] MMA.323216 R216[4:2][2:1].f32, R228[2:1][1:1].bf16.row, R75[1:1][2:1].bf16.row, R216[4:2][2:1].f32
[N-wD---] MMA.323216 R32[4:2][2:1].f32, R66[2:1][1:1].bf16.row, R77[1:1][2:1].bf16.row, R32[4:2][2:1].f32
[N-wD---] MMA.323216 R192[4:2][2:1].f32, R230[2:1][1:1].bf16.row, R77[1:1][2:1].bf16.row, R192[4:2][2:1].f32
[NswD---]       FOP.MOV R12, C0
[N--D---]       FOP.MOV R13, C0
[N--D---]       FOP.MOV R14, C0
[N--D---]       FOP.MOV R15, C0
[N--D---]       FOP.MOV R16, C0
[N--D---]       FOP.MOV R17, C0
[N--D---]       FOP.MOV R18, C0
[NwsD---]       FOP.MOV R19, C0
[N--D---] MMA.323216 R40[4:2][2:1].f32, R66[2:1][1:1].bf16.row, R79[1:1][2:1].bf16.row, R40[4:2][2:1].f32
[N--D---] MMA.323216 R200[4:2][2:1].f32, R230[2:1][1:1].bf16.row, R79[1:1][2:1].bf16.row, R200[4:2][2:1].f32
[NwsD---]        BIT.LUT.OR.TZ p0, SH13, SH12
[NswD---]        INT.BYP.TE.OP p0, SH36.s32, C0.s32
[NwwD---]        CTRL.BR.ANYP0T BB0_BIAS_END
[NwsD---]    BIT.ROT.LSL R12, C33, R27
[N-wD---]    INT.ADD R13.s32, SH53.s32, R12.s32
[N--D---]    INT.ADD R14.s32, SH56.s32, R12.s32
[N--D---]    INT.ADD R15.s32, SH58.s32, R12.s32
[N--D---]    INT.ADD R16.s32, SH60.s32, R12.s32
[N--D---]    INT.ADD R17.s32, SH61.s32, R12.s32
[N--D---]    INT.ADD R18.s32, SH62.s32, R12.s32
[N-sD---]    INT.ADD R19.s32, SH63.s32, R12.s32
[N-wD-s-]        DMA.LD.B16 R12.l, SH[12:13], R12, _, _, _, _,  SH[12:14]
[N--D-s-]        DMA.LD.B16 R13.l, SH[12:13], R13, _, _, _, _,  SH[12:14]
[N--D-s-]        DMA.LD.B16 R14.l, SH[12:13], R14, _, _, _, _,  SH[12:14]
[N--D-s-]        DMA.LD.B16 R15.l, SH[12:13], R15, _, _, _, _,  SH[12:14]
[N--D-s-]        DMA.LD.B16 R16.l, SH[12:13], R16, _, _, _, _,  SH[12:14]
[N--D-s-]        DMA.LD.B16 R17.l, SH[12:13], R17, _, _, _, _,  SH[12:14]
[N--D-s-]        DMA.LD.B16 R18.l, SH[12:13], R18, _, _, _, _,  SH[12:14]
[N--D-s-]        DMA.LD.B16 R19.l, SH[12:13], R19, _, _, _, _,  SH[12:14]
BB0_BIAS_END:
[N--D---] MMA.323216 R48[4:2][2:1].f32, R66[2:1][1:1].bf16.row, R81[1:1][2:1].bf16.row, R48[4:2][2:1].f32
[N--D---] MMA.323216 R208[4:2][2:1].f32, R230[2:1][1:1].bf16.row, R81[1:1][2:1].bf16.row, R208[4:2][2:1].f32
[N-sDww-] MMA.323216 R56[4:2][2:1].f32, R66[2:1][1:1].bf16.row, R83[1:1][2:1].bf16.row, R56[4:2][2:1].f32
[N-sDww-] MMA.323216 R216[4:2][2:1].f32, R230[2:1][1:1].bf16.row, R83[1:1][2:1].bf16.row, R216[4:2][2:1].f32
[NswD---]       INT.MADD R28.s32, SH33.s32, R27.s32, R26.s32
[NwsD---]       INT.MADD R28.s32, SH40.s32, R28.s32, R0.s32
[NswD---]       BIT.ROT.LSL R28, C33, R28
[NwsD---]       FOP.MOV R30, SH33
[NswD---]       INT.ADD R3.s32, SH28.s32, R26.neg.s32
[NwsD---]       INT.ADD R4.s32, SH29.s32, R27.neg.s32
[NswD---]       INT.ADD R107.s32, C0.s32, R28.s32
[NwsD---]       INT.ADD R108.s32, SH53.s32, R28.s32
[NswD---]       INT.ADD R109.s32, SH56.s32, R28.s32
[NwsD---]       INT.ADD R110.s32, SH58.s32, R28.s32
[NswD---]       INT.ADD R111.s32, SH60.s32, R28.s32
[NwsD---]       INT.ADD R112.s32, SH61.s32, R28.s32
[NswD---]       INT.MUL R29.s32, C39.s32,  R30.s32
[NwsD---]       INT.ADD R113.s32, SH62.s32, R28.s32
[NswD---]       INT.ADD R114.s32, SH63.s32, R28.s32
[N-wD---] FOP.MUL R68, R12.l.bf16, SH36
[N--D---] FOP.MUL R69, R13.l.bf16, SH36
[N--D---] FOP.FMA R32.l.bf16, SH34, R32, R68
[N--D---] FOP.FMA R33.l.bf16, SH34, R33, R69
[N--D---] FOP.MUL R70, R14.l.bf16, SH36
[N--D---] FOP.MUL R71, R15.l.bf16, SH36
[N--D---] FOP.FMA R40.l.bf16, SH34, R40, R70
[N--D---] FOP.FMA R41.l.bf16, SH34, R41, R71
[N--D---] FOP.MUL R72, R16.l.bf16, SH36
[N--D---] FOP.MUL R73, R17.l.bf16, SH36
[N--D---] FOP.FMA R48.l.bf16, SH34, R48, R72
[N--D---] FOP.FMA R49.l.bf16, SH34, R49, R73
[N--D---] FOP.MUL R74, R18.l.bf16, SH36
[N--D---] FOP.MUL R75, R19.l.bf16, SH36
[N--D---] FOP.FMA R56.l.bf16, SH34, R56, R74
[N-sD---] FOP.FMA R57.l.bf16, SH34, R57, R75
[NswD---]       INT.BYP.TG p0, R3.s32, C0.s32
[NwsD---]       INT.BYP.TG.AP p0, R4.s32, C0.s32
[NswD---]   P0  DMA.ST.B16 R32.l, SH[0:1], R107, _, _, _, _,  SH[0:2]
[NwsD---]       INT.BYP.TG.AP p0, R4.s32, C39.s32
[NswD---]   P0  DMA.ST.B16 R33.l, SH[0:1], R108, _, _, _, _,  SH[0:2]
[NwsD---]       INT.BYP.TG.AP p0, R4.s32, SH53.s32
[NswD---]   P0  DMA.ST.B16 R40.l, SH[0:1], R109, _, _, _, _,  SH[0:2]
[NwsD---]       INT.BYP.TG.AP p0, R4.s32, SH54.s32
[NswD---]   P0  DMA.ST.B16 R41.l, SH[0:1], R110, _, _, _, _,  SH[0:2]
[NwsD---]       INT.BYP.TG.AP p0, R4.s32, SH56.s32
[NswD---]   P0  DMA.ST.B16 R48.l, SH[0:1], R111, _, _, _, _,  SH[0:2]
[NwsD---]       INT.BYP.TG.AP p0, R4.s32, SH57.s32
[NswD---]   P0  DMA.ST.B16 R49.l, SH[0:1], R112, _, _, _, _,  SH[0:2]
[NwsD---]       INT.BYP.TG.AP p0, R4.s32, SH58.s32
[NswD---]   P0  DMA.ST.B16 R56.l, SH[0:1], R113, _, _, _, _,  SH[0:2]
[NwsD---]       INT.BYP.TG.AP p0, R4.s32, SH59.s32
[NswD---]   P0  DMA.ST.B16 R57.l, SH[0:1], R114, _, _, _, _,  SH[0:2]
[NwwD---] INT.ADD R107.s32, R29.s32, R107.s32
[N--D---] INT.ADD R108.s32, R29.s32, R108.s32
[N--D---] INT.ADD R109.s32, R29.s32, R109.s32
[N--D---] INT.ADD R110.s32, R29.s32, R110.s32
[N--D---] INT.ADD R111.s32, R29.s32, R111.s32
[N--D---] INT.ADD R112.s32, R29.s32, R112.s32
[N--D---] INT.ADD R113.s32, R29.s32, R113.s32
[N-sD---] INT.ADD R114.s32, R29.s32, R114.s32
[N-wD---] FOP.MUL R68, R12.l.bf16, SH36
[N--D---] FOP.MUL R69, R13.l.bf16, SH36
[N--D---] FOP.FMA R34.l.bf16, SH34, R34, R68
[N--D---] FOP.FMA R35.l.bf16, SH34, R35, R69
[N--D---] FOP.MUL R70, R14.l.bf16, SH36
[N--D---] FOP.MUL R71, R15.l.bf16, SH36
[N--D---] FOP.FMA R42.l.bf16, SH34, R42, R70
[N--D---] FOP.FMA R43.l.bf16, SH34, R43, R71
[N--D---] FOP.MUL R72, R16.l.bf16, SH36
[N--D---] FOP.MUL R73, R17.l.bf16, SH36
[N--D---] FOP.FMA R50.l.bf16, SH34, R50, R72
[N--D---] FOP.FMA R51.l.bf16, SH34, R51, R73
[N--D---] FOP.MUL R74, R18.l.bf16, SH36
[N--D---] FOP.MUL R75, R19.l.bf16, SH36
[N--D---] FOP.FMA R58.l.bf16, SH34, R58, R74
[N-sD---] FOP.FMA R59.l.bf16, SH34, R59, R75
[NwsD---]       INT.BYP.TG p0, R3.s32, C46.s32
[NswD---]       INT.BYP.TG.AP p0, R4.s32, C0.s32
[NwsD---]   P0  DMA.ST.B16 R34.l, SH[0:1], R107, _, _, _, _,  SH[0:2]
[NswD---]       INT.BYP.TG.AP p0, R4.s32, C39.s32
[NwsD---]   P0  DMA.ST.B16 R35.l, SH[0:1], R108, _, _, _, _,  SH[0:2]
[NswD---]       INT.BYP.TG.AP p0, R4.s32, SH53.s32
[NwsD---]   P0  DMA.ST.B16 R42.l, SH[0:1], R109, _, _, _, _,  SH[0:2]
[NswD---]       INT.BYP.TG.AP p0, R4.s32, SH54.s32
[NwsD---]   P0  DMA.ST.B16 R43.l, SH[0:1], R110, _, _, _, _,  SH[0:2]
[NswD---]       INT.BYP.TG.AP p0, R4.s32, SH56.s32
[NwsD---]   P0  DMA.ST.B16 R50.l, SH[0:1], R111, _, _, _, _,  SH[0:2]
[NswD---]       INT.BYP.TG.AP p0, R4.s32, SH57.s32
[NwsD---]   P0  DMA.ST.B16 R51.l, SH[0:1], R112, _, _, _, _,  SH[0:2]
[NswD---]       INT.BYP.TG.AP p0, R4.s32, SH58.s32
[NwsD---]   P0  DMA.ST.B16 R58.l, SH[0:1], R113, _, _, _, _,  SH[0:2]
[NswD---]       INT.BYP.TG.AP p0, R4.s32, SH59.s32
[NwsD---]   P0  DMA.ST.B16 R59.l, SH[0:1], R114, _, _, _, _,  SH[0:2]
[NwwD---] INT.ADD R107.s32, R29.s32, R107.s32
[N--D---] INT.ADD R108.s32, R29.s32, R108.s32
[N--D---] INT.ADD R109.s32, R29.s32, R109.s32
[N--D---] INT.ADD R110.s32, R29.s32, R110.s32
[N--D---] INT.ADD R111.s32, R29.s32, R111.s32
[N--D---] INT.ADD R112.s32, R29.s32, R112.s32
[N--D---] INT.ADD R113.s32, R29.s32, R113.s32
[N-sD---] INT.ADD R114.s32, R29.s32, R114.s32
[N-wD---] FOP.MUL R68, R12.l.bf16, SH36
[N--D---] FOP.MUL R69, R13.l.bf16, SH36
[N--D---] FOP.FMA R36.l.bf16, SH34, R36, R68
[N--D---] FOP.FMA R37.l.bf16, SH34, R37, R69
[N--D---] FOP.MUL R70, R14.l.bf16, SH36
[N--D---] FOP.MUL R71, R15.l.bf16, SH36
[N--D---] FOP.FMA R44.l.bf16, SH34, R44, R70
[N--D---] FOP.FMA R45.l.bf16, SH34, R45, R71
[N--D---] FOP.MUL R72, R16.l.bf16, SH36
[N--D---] FOP.MUL R73, R17.l.bf16, SH36
[N--D---] FOP.FMA R52.l.bf16, SH34, R52, R72
[N--D---] FOP.FMA R53.l.bf16, SH34, R53, R73
[N--D---] FOP.MUL R74, R18.l.bf16, SH36
[N--D---] FOP.MUL R75, R19.l.bf16, SH36
[N--D---] FOP.FMA R60.l.bf16, SH34, R60, R74
[N-sD---] FOP.FMA R61.l.bf16, SH34, R61, R75
[NswD---]       INT.BYP.TG p0, R3.s32, C39.s32
[NwsD---]       INT.BYP.TG.AP p0, R4.s32, C0.s32
[NswD---]   P0  DMA.ST.B16 R36.l, SH[0:1], R107, _, _, _, _,  SH[0:2]
[NwsD---]       INT.BYP.TG.AP p0, R4.s32, C39.s32
[NswD---]   P0  DMA.ST.B16 R37.l, SH[0:1], R108, _, _, _, _,  SH[0:2]
[NwsD---]       INT.BYP.TG.AP p0, R4.s32, SH53.s32
[NswD---]   P0  DMA.ST.B16 R44.l, SH[0:1], R109, _, _, _, _,  SH[0:2]
[NwsD---]       INT.BYP.TG.AP p0, R4.s32, SH54.s32
[NswD---]   P0  DMA.ST.B16 R45.l, SH[0:1], R110, _, _, _, _,  SH[0:2]
[NwsD---]       INT.BYP.TG.AP p0, R4.s32, SH56.s32
[NswD---]   P0  DMA.ST.B16 R52.l, SH[0:1], R111, _, _, _, _,  SH[0:2]
[NwsD---]       INT.BYP.TG.AP p0, R4.s32, SH57.s32
[NswD---]   P0  DMA.ST.B16 R53.l, SH[0:1], R112, _, _, _, _,  SH[0:2]
[NwsD---]       INT.BYP.TG.AP p0, R4.s32, SH58.s32
[NswD---]   P0  DMA.ST.B16 R60.l, SH[0:1], R113, _, _, _, _,  SH[0:2]
[NwsD---]       INT.BYP.TG.AP p0, R4.s32, SH59.s32
[NswD---]   P0  DMA.ST.B16 R61.l, SH[0:1], R114, _, _, _, _,  SH[0:2]
[NwwD---] INT.ADD R107.s32, R29.s32, R107.s32
[N--D---] INT.ADD R108.s32, R29.s32, R108.s32
[N--D---] INT.ADD R109.s32, R29.s32, R109.s32
[N--D---] INT.ADD R110.s32, R29.s32, R110.s32
[N--D---] INT.ADD R111.s32, R29.s32, R111.s32
[N--D---] INT.ADD R112.s32, R29.s32, R112.s32
[N--D---] INT.ADD R113.s32, R29.s32, R113.s32
[N-sD---] INT.ADD R114.s32, R29.s32, R114.s32
[N-wD---] FOP.MUL R68, R12.l.bf16, SH36
[N--D---] FOP.MUL R69, R13.l.bf16, SH36
[N--D---] FOP.FMA R38.l.bf16, SH34, R38, R68
[N--D---] FOP.FMA R39.l.bf16, SH34, R39, R69
[N--D---] FOP.MUL R70, R14.l.bf16, SH36
[N--D---] FOP.MUL R71, R15.l.bf16, SH36
[N--D---] FOP.FMA R46.l.bf16, SH34, R46, R70
[N--D---] FOP.FMA R47.l.bf16, SH34, R47, R71
[N--D---] FOP.MUL R72, R16.l.bf16, SH36
[N--D---] FOP.MUL R73, R17.l.bf16, SH36
[N--D---] FOP.FMA R54.l.bf16, SH34, R54, R72
[N--D---] FOP.FMA R55.l.bf16, SH34, R55, R73
[N--D---] FOP.MUL R74, R18.l.bf16, SH36
[N--D---] FOP.MUL R75, R19.l.bf16, SH36
[N--D---] FOP.FMA R62.l.bf16, SH34, R62, R74
[N-sD---] FOP.FMA R63.l.bf16, SH34, R63, R75
[NwsD---]       INT.BYP.TG p0, R3.s32, C48.s32
[NswD---]       INT.BYP.TG.AP p0, R4.s32, C0.s32
[NwsD---]   P0  DMA.ST.B16 R38.l, SH[0:1], R107, _, _, _, _,  SH[0:2]
[NswD---]       INT.BYP.TG.AP p0, R4.s32, C39.s32
[NwsD---]   P0  DMA.ST.B16 R39.l, SH[0:1], R108, _, _, _, _,  SH[0:2]
[NswD---]       INT.BYP.TG.AP p0, R4.s32, SH53.s32
[NwsD---]   P0  DMA.ST.B16 R46.l, SH[0:1], R109, _, _, _, _,  SH[0:2]
[NswD---]       INT.BYP.TG.AP p0, R4.s32, SH54.s32
[NwsD---]   P0  DMA.ST.B16 R47.l, SH[0:1], R110, _, _, _, _,  SH[0:2]
[NswD---]       INT.BYP.TG.AP p0, R4.s32, SH56.s32
[NwsD---]   P0  DMA.ST.B16 R54.l, SH[0:1], R111, _, _, _, _,  SH[0:2]
[NswD---]       INT.BYP.TG.AP p0, R4.s32, SH57.s32
[NwsD---]   P0  DMA.ST.B16 R55.l, SH[0:1], R112, _, _, _, _,  SH[0:2]
[NswD---]       INT.BYP.TG.AP p0, R4.s32, SH58.s32
[NwsD---]   P0  DMA.ST.B16 R62.l, SH[0:1], R113, _, _, _, _,  SH[0:2]
[NswD---]       INT.BYP.TG.AP p0, R4.s32, SH59.s32
[NwsD---]   P0  DMA.ST.B16 R63.l, SH[0:1], R114, _, _, _, _,  SH[0:2]
[NwwD---] INT.ADD R107.s32, R29.s32, R107.s32
[N--D---] INT.ADD R108.s32, R29.s32, R108.s32
[N--D---] INT.ADD R109.s32, R29.s32, R109.s32
[N--D---] INT.ADD R110.s32, R29.s32, R110.s32
[N--D---] INT.ADD R111.s32, R29.s32, R111.s32
[N--D---] INT.ADD R112.s32, R29.s32, R112.s32
[N--D---] INT.ADD R113.s32, R29.s32, R113.s32
[N-sD---] INT.ADD R114.s32, R29.s32, R114.s32
[Nw-D---]        CTRL.NOP
[NswD---] INT.ADD R26.s32, SH53.s32, R26.s32
[N-wD---] CTRL.NOP
[NswD---]       INT.MADD R28.s32, SH33.s32, R27.s32, R26.s32
[NwsD---]       INT.MADD R28.s32, SH40.s32, R28.s32, R0.s32
[NswD---]       BIT.ROT.LSL R28, C33, R28
[NwsD---]       FOP.MOV R30, SH33
[NswD---]       INT.ADD R3.s32, SH28.s32, R26.neg.s32
[NwsD---]       INT.ADD R4.s32, SH29.s32, R27.neg.s32
[NswD---]       INT.ADD R107.s32, C0.s32, R28.s32
[NwsD---]       INT.ADD R108.s32, SH53.s32, R28.s32
[NswD---]       INT.ADD R109.s32, SH56.s32, R28.s32
[NwsD---]       INT.ADD R110.s32, SH58.s32, R28.s32
[NswD---]       INT.ADD R111.s32, SH60.s32, R28.s32
[NwsD---]       INT.ADD R112.s32, SH61.s32, R28.s32
[NswD---]       INT.MUL R29.s32, C39.s32,  R30.s32
[NwsD---]       INT.ADD R113.s32, SH62.s32, R28.s32
[NswD---]       INT.ADD R114.s32, SH63.s32, R28.s32
[N-wD---] FOP.MUL R68, R12.l.bf16, SH36
[N--D---] FOP.MUL R69, R13.l.bf16, SH36
[N--D---] FOP.FMA R192.l.bf16, SH34, R192, R68
[N--D---] FOP.FMA R193.l.bf16, SH34, R193, R69
[N--D---] FOP.MUL R70, R14.l.bf16, SH36
[N--D---] FOP.MUL R71, R15.l.bf16, SH36
[N--D---] FOP.FMA R200.l.bf16, SH34, R200, R70
[N--D---] FOP.FMA R201.l.bf16, SH34, R201, R71
[N--D---] FOP.MUL R72, R16.l.bf16, SH36
[N--D---] FOP.MUL R73, R17.l.bf16, SH36
[N--D---] FOP.FMA R208.l.bf16, SH34, R208, R72
[N--D---] FOP.FMA R209.l.bf16, SH34, R209, R73
[N--D---] FOP.MUL R74, R18.l.bf16, SH36
[N--D---] FOP.MUL R75, R19.l.bf16, SH36
[N--D---] FOP.FMA R216.l.bf16, SH34, R216, R74
[N-sD---] FOP.FMA R217.l.bf16, SH34, R217, R75
[NswD---]       INT.BYP.TG p0, R3.s32, C0.s32
[NwsD---]       INT.BYP.TG.AP p0, R4.s32, C0.s32
[NswD---]   P0  DMA.ST.B16 R192.l, SH[0:1], R107, _, _, _, _,  SH[0:2]
[NwsD---]       INT.BYP.TG.AP p0, R4.s32, C39.s32
[NswD---]   P0  DMA.ST.B16 R193.l, SH[0:1], R108, _, _, _, _,  SH[0:2]
[NwsD---]       INT.BYP.TG.AP p0, R4.s32, SH53.s32
[NswD---]   P0  DMA.ST.B16 R200.l, SH[0:1], R109, _, _, _, _,  SH[0:2]
[NwsD---]       INT.BYP.TG.AP p0, R4.s32, SH54.s32
[NswD---]   P0  DMA.ST.B16 R201.l, SH[0:1], R110, _, _, _, _,  SH[0:2]
[NwsD---]       INT.BYP.TG.AP p0, R4.s32, SH56.s32
[NswD---]   P0  DMA.ST.B16 R208.l, SH[0:1], R111, _, _, _, _,  SH[0:2]
[NwsD---]       INT.BYP.TG.AP p0, R4.s32, SH57.s32
[NswD---]   P0  DMA.ST.B16 R209.l, SH[0:1], R112, _, _, _, _,  SH[0:2]
[NwsD---]       INT.BYP.TG.AP p0, R4.s32, SH58.s32
[NswD---]   P0  DMA.ST.B16 R216.l, SH[0:1], R113, _, _, _, _,  SH[0:2]
[NwsD---]       INT.BYP.TG.AP p0, R4.s32, SH59.s32
[NswD---]   P0  DMA.ST.B16 R217.l, SH[0:1], R114, _, _, _, _,  SH[0:2]
[NwwD---] INT.ADD R107.s32, R29.s32, R107.s32
[N--D---] INT.ADD R108.s32, R29.s32, R108.s32
[N--D---] INT.ADD R109.s32, R29.s32, R109.s32
[N--D---] INT.ADD R110.s32, R29.s32, R110.s32
[N--D---] INT.ADD R111.s32, R29.s32, R111.s32
[N--D---] INT.ADD R112.s32, R29.s32, R112.s32
[N--D---] INT.ADD R113.s32, R29.s32, R113.s32
[N-sD---] INT.ADD R114.s32, R29.s32, R114.s32
[N-wD---] FOP.MUL R68, R12.l.bf16, SH36
[N--D---] FOP.MUL R69, R13.l.bf16, SH36
[N--D---] FOP.FMA R194.l.bf16, SH34, R194, R68
[N--D---] FOP.FMA R195.l.bf16, SH34, R195, R69
[N--D---] FOP.MUL R70, R14.l.bf16, SH36
[N--D---] FOP.MUL R71, R15.l.bf16, SH36
[N--D---] FOP.FMA R202.l.bf16, SH34, R202, R70
[N--D---] FOP.FMA R203.l.bf16, SH34, R203, R71
[N--D---] FOP.MUL R72, R16.l.bf16, SH36
[N--D---] FOP.MUL R73, R17.l.bf16, SH36
[N--D---] FOP.FMA R210.l.bf16, SH34, R210, R72
[N--D---] FOP.FMA R211.l.bf16, SH34, R211, R73
[N--D---] FOP.MUL R74, R18.l.bf16, SH36
[N--D---] FOP.MUL R75, R19.l.bf16, SH36
[N--D---] FOP.FMA R218.l.bf16, SH34, R218, R74
[N-sD---] FOP.FMA R219.l.bf16, SH34, R219, R75
[NwsD---]       INT.BYP.TG p0, R3.s32, C46.s32
[NswD---]       INT.BYP.TG.AP p0, R4.s32, C0.s32
[NwsD---]   P0  DMA.ST.B16 R194.l, SH[0:1], R107, _, _, _, _,  SH[0:2]
[NswD---]       INT.BYP.TG.AP p0, R4.s32, C39.s32
[NwsD---]   P0  DMA.ST.B16 R195.l, SH[0:1], R108, _, _, _, _,  SH[0:2]
[NswD---]       INT.BYP.TG.AP p0, R4.s32, SH53.s32
[NwsD---]   P0  DMA.ST.B16 R202.l, SH[0:1], R109, _, _, _, _,  SH[0:2]
[NswD---]       INT.BYP.TG.AP p0, R4.s32, SH54.s32
[NwsD---]   P0  DMA.ST.B16 R203.l, SH[0:1], R110, _, _, _, _,  SH[0:2]
[NswD---]       INT.BYP.TG.AP p0, R4.s32, SH56.s32
[NwsD---]   P0  DMA.ST.B16 R210.l, SH[0:1], R111, _, _, _, _,  SH[0:2]
[NswD---]       INT.BYP.TG.AP p0, R4.s32, SH57.s32
[NwsD---]   P0  DMA.ST.B16 R211.l, SH[0:1], R112, _, _, _, _,  SH[0:2]
[NswD---]       INT.BYP.TG.AP p0, R4.s32, SH58.s32
[NwsD---]   P0  DMA.ST.B16 R218.l, SH[0:1], R113, _, _, _, _,  SH[0:2]
[NswD---]       INT.BYP.TG.AP p0, R4.s32, SH59.s32
[NwsD---]   P0  DMA.ST.B16 R219.l, SH[0:1], R114, _, _, _, _,  SH[0:2]
[NwwD---] INT.ADD R107.s32, R29.s32, R107.s32
[N--D---] INT.ADD R108.s32, R29.s32, R108.s32
[N--D---] INT.ADD R109.s32, R29.s32, R109.s32
[N--D---] INT.ADD R110.s32, R29.s32, R110.s32
[N--D---] INT.ADD R111.s32, R29.s32, R111.s32
[N--D---] INT.ADD R112.s32, R29.s32, R112.s32
[N--D---] INT.ADD R113.s32, R29.s32, R113.s32
[N-sD---] INT.ADD R114.s32, R29.s32, R114.s32
[N-wD---] FOP.MUL R68, R12.l.bf16, SH36
[N--D---] FOP.MUL R69, R13.l.bf16, SH36
[N--D---] FOP.FMA R196.l.bf16, SH34, R196, R68
[N--D---] FOP.FMA R197.l.bf16, SH34, R197, R69
[N--D---] FOP.MUL R70, R14.l.bf16, SH36
[N--D---] FOP.MUL R71, R15.l.bf16, SH36
[N--D---] FOP.FMA R204.l.bf16, SH34, R204, R70
[N--D---] FOP.FMA R205.l.bf16, SH34, R205, R71
[N--D---] FOP.MUL R72, R16.l.bf16, SH36
[N--D---] FOP.MUL R73, R17.l.bf16, SH36
[N--D---] FOP.FMA R212.l.bf16, SH34, R212, R72
[N--D---] FOP.FMA R213.l.bf16, SH34, R213, R73
[N--D---] FOP.MUL R74, R18.l.bf16, SH36
[N--D---] FOP.MUL R75, R19.l.bf16, SH36
[N--D---] FOP.FMA R220.l.bf16, SH34, R220, R74
[N-sD---] FOP.FMA R221.l.bf16, SH34, R221, R75
[NswD---]       INT.BYP.TG p0, R3.s32, C39.s32
[NwsD---]       INT.BYP.TG.AP p0, R4.s32, C0.s32
[NswD---]   P0  DMA.ST.B16 R196.l, SH[0:1], R107, _, _, _, _,  SH[0:2]
[NwsD---]       INT.BYP.TG.AP p0, R4.s32, C39.s32
[NswD---]   P0  DMA.ST.B16 R197.l, SH[0:1], R108, _, _, _, _,  SH[0:2]
[NwsD---]       INT.BYP.TG.AP p0, R4.s32, SH53.s32
[NswD---]   P0  DMA.ST.B16 R204.l, SH[0:1], R109, _, _, _, _,  SH[0:2]
[NwsD---]       INT.BYP.TG.AP p0, R4.s32, SH54.s32
[NswD---]   P0  DMA.ST.B16 R205.l, SH[0:1], R110, _, _, _, _,  SH[0:2]
[NwsD---]       INT.BYP.TG.AP p0, R4.s32, SH56.s32
[NswD---]   P0  DMA.ST.B16 R212.l, SH[0:1], R111, _, _, _, _,  SH[0:2]
[NwsD---]       INT.BYP.TG.AP p0, R4.s32, SH57.s32
[NswD---]   P0  DMA.ST.B16 R213.l, SH[0:1], R112, _, _, _, _,  SH[0:2]
[NwsD---]       INT.BYP.TG.AP p0, R4.s32, SH58.s32
[NswD---]   P0  DMA.ST.B16 R220.l, SH[0:1], R113, _, _, _, _,  SH[0:2]
[NwsD---]       INT.BYP.TG.AP p0, R4.s32, SH59.s32
[NswD---]   P0  DMA.ST.B16 R221.l, SH[0:1], R114, _, _, _, _,  SH[0:2]
[NwwD---] INT.ADD R107.s32, R29.s32, R107.s32
[N--D---] INT.ADD R108.s32, R29.s32, R108.s32
[N--D---] INT.ADD R109.s32, R29.s32, R109.s32
[N--D---] INT.ADD R110.s32, R29.s32, R110.s32
[N--D---] INT.ADD R111.s32, R29.s32, R111.s32
[N--D---] INT.ADD R112.s32, R29.s32, R112.s32
[N--D---] INT.ADD R113.s32, R29.s32, R113.s32
[N-sD---] INT.ADD R114.s32, R29.s32, R114.s32
[N-wD---] FOP.MUL R68, R12.l.bf16, SH36
[N--D---] FOP.MUL R69, R13.l.bf16, SH36
[N--D---] FOP.FMA R198.l.bf16, SH34, R198, R68
[N--D---] FOP.FMA R199.l.bf16, SH34, R199, R69
[N--D---] FOP.MUL R70, R14.l.bf16, SH36
[N--D---] FOP.MUL R71, R15.l.bf16, SH36
[N--D---] FOP.FMA R206.l.bf16, SH34, R206, R70
[N--D---] FOP.FMA R207.l.bf16, SH34, R207, R71
[N--D---] FOP.MUL R72, R16.l.bf16, SH36
[N--D---] FOP.MUL R73, R17.l.bf16, SH36
[N--D---] FOP.FMA R214.l.bf16, SH34, R214, R72
[N--D---] FOP.FMA R215.l.bf16, SH34, R215, R73
[N--D---] FOP.MUL R74, R18.l.bf16, SH36
[N--D---] FOP.MUL R75, R19.l.bf16, SH36
[N--D---] FOP.FMA R222.l.bf16, SH34, R222, R74
[N-sD---] FOP.FMA R223.l.bf16, SH34, R223, R75
[NwsD---]       INT.BYP.TG p0, R3.s32, C48.s32
[NswD---]       INT.BYP.TG.AP p0, R4.s32, C0.s32
[NwsD---]   P0  DMA.ST.B16 R198.l, SH[0:1], R107, _, _, _, _,  SH[0:2]
[NswD---]       INT.BYP.TG.AP p0, R4.s32, C39.s32
[NwsD---]   P0  DMA.ST.B16 R199.l, SH[0:1], R108, _, _, _, _,  SH[0:2]
[NswD---]       INT.BYP.TG.AP p0, R4.s32, SH53.s32
[NwsD---]   P0  DMA.ST.B16 R206.l, SH[0:1], R109, _, _, _, _,  SH[0:2]
[NswD---]       INT.BYP.TG.AP p0, R4.s32, SH54.s32
[NwsD---]   P0  DMA.ST.B16 R207.l, SH[0:1], R110, _, _, _, _,  SH[0:2]
[NswD---]       INT.BYP.TG.AP p0, R4.s32, SH56.s32
[NwsD---]   P0  DMA.ST.B16 R214.l, SH[0:1], R111, _, _, _, _,  SH[0:2]
[NswD---]       INT.BYP.TG.AP p0, R4.s32, SH57.s32
[NwsD---]   P0  DMA.ST.B16 R215.l, SH[0:1], R112, _, _, _, _,  SH[0:2]
[NswD---]       INT.BYP.TG.AP p0, R4.s32, SH58.s32
[NwsD---]   P0  DMA.ST.B16 R222.l, SH[0:1], R113, _, _, _, _,  SH[0:2]
[NswD---]       INT.BYP.TG.AP p0, R4.s32, SH59.s32
[NwsD---]   P0  DMA.ST.B16 R223.l, SH[0:1], R114, _, _, _, _,  SH[0:2]
[NwwD---] INT.ADD R107.s32, R29.s32, R107.s32
[N--D---] INT.ADD R108.s32, R29.s32, R108.s32
[N--D---] INT.ADD R109.s32, R29.s32, R109.s32
[N--D---] INT.ADD R110.s32, R29.s32, R110.s32
[N--D---] INT.ADD R111.s32, R29.s32, R111.s32
[N--D---] INT.ADD R112.s32, R29.s32, R112.s32
[N--D---] INT.ADD R113.s32, R29.s32, R113.s32
[N-sD---] INT.ADD R114.s32, R29.s32, R114.s32
[Nw-D---]        CTRL.NOP
[N-wD---] CTRL.END
.Lfunc_end0:
    .size   gate_tail64, .Lfunc_end0-gate_tail64




    .type   llvm.mtgpu.kernel.gate_tail64.sm,@object
    .local  llvm.mtgpu.kernel.gate_tail64.sm
    .comm   llvm.mtgpu.kernel.gate_tail64.sm,12288,4

    .addrsig
    .mtgpu_metadata.start
---
mtgpu.kernels:
  - .arch_id:        220
    .args:
      - .argBase:
          .address_space:  0
          .align:          16
          .isVolatile:     false
          .layout:         0
          .name:           output_ptr
          .offset:         0
          .reg_bank:       3
          .size:           8
          .type:           14
        .input_mode:     0
        .kind:           18
      - .argBase:
          .address_space:  0
          .align:          4
          .isVolatile:     false
          .layout:         0
          .name:           out_buffer_size
          .offset:         2
          .reg_bank:       3
          .size:           4
          .type:           6
        .input_mode:     0
        .kind:           18
      - .argBase:
          .address_space:  0
          .align:          4
          .isVolatile:     false
          .layout:         0
          .name:           _0
          .offset:         3
          .reg_bank:       3
          .size:           4
          .type:           6
        .input_mode:     0
        .kind:           18
      - .argBase:
          .address_space:  0
          .align:          16
          .isVolatile:     false
          .layout:         0
          .name:           input_a
          .offset:         4
          .reg_bank:       3
          .size:           8
          .type:           14
        .input_mode:     0
        .kind:           18
      - .argBase:
          .address_space:  0
          .align:          4
          .isVolatile:     false
          .layout:         0
          .name:           a_buffer_size
          .offset:         6
          .reg_bank:       3
          .size:           4
          .type:           6
        .input_mode:     0
        .kind:           18
      - .argBase:
          .address_space:  0
          .align:          4
          .isVolatile:     false
          .layout:         0
          .name:           _1
          .offset:         7
          .reg_bank:       3
          .size:           4
          .type:           6
        .input_mode:     0
        .kind:           18
      - .argBase:
          .address_space:  0
          .align:          16
          .isVolatile:     false
          .layout:         0
          .name:           input_b
          .offset:         8
          .reg_bank:       3
          .size:           8
          .type:           14
        .input_mode:     0
        .kind:           18
      - .argBase:
          .address_space:  0
          .align:          4
          .isVolatile:     false
          .layout:         0
          .name:           b_buffer_size
          .offset:         10
          .reg_bank:       3
          .size:           4
          .type:           6
        .input_mode:     0
        .kind:           18
      - .argBase:
          .address_space:  0
          .align:          4
          .isVolatile:     false
          .layout:         0
          .name:           _2
          .offset:         11
          .reg_bank:       3
          .size:           4
          .type:           6
        .input_mode:     0
        .kind:           18
      - .argBase:
          .address_space:  0
          .align:          16
          .isVolatile:     false
          .layout:         0
          .name:           input_bias
          .offset:         12
          .reg_bank:       3
          .size:           8
          .type:           14
        .input_mode:     0
        .kind:           18
      - .argBase:
          .address_space:  0
          .align:          4
          .isVolatile:     false
          .layout:         0
          .name:           bias_buffer_size
          .offset:         14
          .reg_bank:       3
          .size:           4
          .type:           6
        .input_mode:     0
        .kind:           18
      - .argBase:
          .address_space:  0
          .align:          4
          .isVolatile:     false
          .layout:         0
          .name:           _3
          .offset:         15
          .reg_bank:       3
          .size:           4
          .type:           6
        .input_mode:     0
        .kind:           18
      - .argBase:
          .address_space:  0
          .align:          16
          .isVolatile:     false
          .layout:         0
          .name:           input_z
          .offset:         16
          .reg_bank:       3
          .size:           8
          .type:           14
        .input_mode:     0
        .kind:           18
      - .argBase:
          .address_space:  0
          .align:          4
          .isVolatile:     false
          .layout:         0
          .name:           input_z_buffer_size
          .offset:         18
          .reg_bank:       3
          .size:           4
          .type:           6
        .input_mode:     0
        .kind:           18
      - .argBase:
          .address_space:  0
          .align:          4
          .isVolatile:     false
          .layout:         0
          .name:           _4
          .offset:         19
          .reg_bank:       3
          .size:           4
          .type:           6
        .input_mode:     0
        .kind:           18
      - .argBase:
          .address_space:  0
          .align:          16
          .isVolatile:     false
          .layout:         0
          .name:           input_a_scales
          .offset:         20
          .reg_bank:       3
          .size:           8
          .type:           14
        .input_mode:     0
        .kind:           18
      - .argBase:
          .address_space:  0
          .align:          4
          .isVolatile:     false
          .layout:         0
          .name:           a_scales_buffer_size
          .offset:         22
          .reg_bank:       3
          .size:           4
          .type:           6
        .input_mode:     0
        .kind:           18
      - .argBase:
          .address_space:  0
          .align:          4
          .isVolatile:     false
          .layout:         0
          .name:           _5
          .offset:         23
          .reg_bank:       3
          .size:           4
          .type:           6
        .input_mode:     0
        .kind:           18
      - .argBase:
          .address_space:  0
          .align:          16
          .isVolatile:     false
          .layout:         0
          .name:           input_b_scales
          .offset:         24
          .reg_bank:       3
          .size:           8
          .type:           14
        .input_mode:     0
        .kind:           18
      - .argBase:
          .address_space:  0
          .align:          4
          .isVolatile:     false
          .layout:         0
          .name:           b_scales_buffer_size
          .offset:         26
          .reg_bank:       3
          .size:           4
          .type:           6
        .input_mode:     0
        .kind:           18
      - .argBase:
          .address_space:  0
          .align:          4
          .isVolatile:     false
          .layout:         0
          .name:           _6
          .offset:         27
          .reg_bank:       3
          .size:           4
          .type:           6
        .input_mode:     0
        .kind:           18
      - .argBase:
          .address_space:  0
          .align:          4
          .isVolatile:     false
          .layout:         0
          .name:           nr_m
          .offset:         28
          .reg_bank:       3
          .size:           4
          .type:           6
        .input_mode:     0
        .kind:           18
      - .argBase:
          .address_space:  0
          .align:          4
          .isVolatile:     false
          .layout:         0
          .name:           nr_n
          .offset:         29
          .reg_bank:       3
          .size:           4
          .type:           6
        .input_mode:     0
        .kind:           18
      - .argBase:
          .address_space:  0
          .align:          4
          .isVolatile:     false
          .layout:         0
          .name:           nr_k
          .offset:         30
          .reg_bank:       3
          .size:           4
          .type:           6
        .input_mode:     0
        .kind:           18
      - .argBase:
          .address_space:  0
          .align:          4
          .isVolatile:     false
          .layout:         0
          .name:           lda
          .offset:         31
          .reg_bank:       3
          .size:           4
          .type:           6
        .input_mode:     0
        .kind:           18
      - .argBase:
          .address_space:  0
          .align:          4
          .isVolatile:     false
          .layout:         0
          .name:           ldb
          .offset:         32
          .reg_bank:       3
          .size:           4
          .type:           6
        .input_mode:     0
        .kind:           18
      - .argBase:
          .address_space:  0
          .align:          4
          .isVolatile:     false
          .layout:         0
          .name:           ldc
          .offset:         33
          .reg_bank:       3
          .size:           4
          .type:           6
        .input_mode:     0
        .kind:           18
      - .argBase:
          .address_space:  0
          .align:          4
          .isVolatile:     false
          .layout:         0
          .name:           alpha
          .offset:         34
          .reg_bank:       3
          .size:           4
          .type:           8
        .input_mode:     0
        .kind:           18
      - .argBase:
          .address_space:  0
          .align:          4
          .isVolatile:     false
          .layout:         0
          .name:           beta
          .offset:         35
          .reg_bank:       3
          .size:           4
          .type:           8
        .input_mode:     0
        .kind:           18
      - .argBase:
          .address_space:  0
          .align:          4
          .isVolatile:     false
          .layout:         0
          .name:           gamma
          .offset:         36
          .reg_bank:       3
          .size:           4
          .type:           8
        .input_mode:     0
        .kind:           18
      - .argBase:
          .address_space:  0
          .align:          4
          .isVolatile:     false
          .layout:         0
          .name:           nr_batch
          .offset:         37
          .reg_bank:       3
          .size:           4
          .type:           6
        .input_mode:     0
        .kind:           18
      - .argBase:
          .address_space:  0
          .align:          4
          .isVolatile:     false
          .layout:         0
          .name:           batch_stride_a
          .offset:         38
          .reg_bank:       3
          .size:           4
          .type:           6
        .input_mode:     0
        .kind:           18
      - .argBase:
          .address_space:  0
          .align:          4
          .isVolatile:     false
          .layout:         0
          .name:           batch_stride_b
          .offset:         39
          .reg_bank:       3
          .size:           4
          .type:           6
        .input_mode:     0
        .kind:           18
      - .argBase:
          .address_space:  0
          .align:          4
          .isVolatile:     false
          .layout:         0
          .name:           batch_stride_c
          .offset:         40
          .reg_bank:       3
          .size:           4
          .type:           6
        .input_mode:     0
        .kind:           18
      - .argBase:
          .address_space:  0
          .align:          0
          .isVolatile:     false
          .layout:         0
          .name:           prog_size
          .offset:         41
          .reg_bank:       3
          .size:           4
          .type:           7
        .input_mode:     0
        .kind:           35
      - .argBase:
          .address_space:  0
          .align:          0
          .isVolatile:     false
          .layout:         0
          .name:           prog_addr
          .offset:         42
          .reg_bank:       3
          .size:           8
          .type:           10
        .input_mode:     0
        .kind:           33
      - .argBase:
          .address_space:  0
          .align:          0
          .isVolatile:     false
          .layout:         0
          .name:           gridDim_x
          .offset:         44
          .reg_bank:       3
          .size:           4
          .type:           0
        .input_mode:     0
        .kind:           13
      - .argBase:
          .address_space:  0
          .align:          0
          .isVolatile:     false
          .layout:         0
          .name:           gridDim_y
          .offset:         45
          .reg_bank:       3
          .size:           4
          .type:           0
        .input_mode:     0
        .kind:           14
      - .argBase:
          .address_space:  0
          .align:          0
          .isVolatile:     false
          .layout:         0
          .name:           gridDim_z
          .offset:         46
          .reg_bank:       3
          .size:           4
          .type:           0
        .input_mode:     0
        .kind:           15
      - .argBase:
          .address_space:  0
          .align:          0
          .isVolatile:     false
          .layout:         0
          .name:           blockDim_x
          .offset:         47
          .reg_bank:       3
          .size:           4
          .type:           0
        .input_mode:     0
        .kind:           9
      - .argBase:
          .address_space:  0
          .align:          0
          .isVolatile:     false
          .layout:         0
          .name:           Global Spill Base
          .offset:         48
          .reg_bank:       3
          .size:           8
          .type:           18
        .input_mode:     0
        .kind:           19
      - .argBase:
          .address_space:  0
          .align:          0
          .isVolatile:     false
          .layout:         0
          .name:           Core Number
          .offset:         50
          .reg_bank:       3
          .size:           4
          .type:           7
        .input_mode:     0
        .kind:           23
      - .argBase:
          .address_space:  0
          .align:          0
          .isVolatile:     false
          .layout:         0
          .name:           blockIdx_x
          .offset:         4
          .reg_bank:       5
          .size:           4
          .type:           0
        .input_mode:     0
        .kind:           5
      - .argBase:
          .address_space:  0
          .align:          0
          .isVolatile:     false
          .layout:         0
          .name:           blockIdx_y
          .offset:         5
          .reg_bank:       5
          .size:           4
          .type:           0
        .input_mode:     0
        .kind:           6
      - .argBase:
          .address_space:  0
          .align:          0
          .isVolatile:     false
          .layout:         0
          .name:           blockIdx_z
          .offset:         6
          .reg_bank:       5
          .size:           4
          .type:           0
        .input_mode:     0
        .kind:           7
      - .argBase:
          .address_space:  0
          .align:          0
          .isVolatile:     false
          .layout:         0
          .name:           threadIdx_x
          .offset:         0
          .reg_bank:       2
          .size:           4
          .type:           0
        .input_mode:     0
        .kind:           1
    .async_bar_count: 0
    .attr_reg_count: 1
    .attrs:          {}
    .barrier_coef:   4294967295
    .clusterX:       0
    .clusterY:       0
    .clusterZ:       0
    .coef_reg_count: 0
    .const_calc_kernel: !str ''
    .constcalc_temp_reg_count: 0
    .global_atomic_count: 0
    .has_barrier:    false
    .has_cluster_barrier: false
    .has_texture: false
    .has_sqmma_conv:    false
    .imm_info:
      .offset:         51
      .reg_bank:       3
      .size:           84
      .values:
        - 9
        - 11
        - 32
        - 48
        - 63
        - 64
        - 80
        - 96
        - 112
        - 128
        - 160
        - 192
        - 224
        - 1061962282
        - 4042322160
        - 65535
        - 4294901760
        - 12
        - 20
        - 255
        - 10
    .indirect_call_flag: false
    .call_flag: false
    .internal_reg_count: 2
    .local_mem_used_in_cluster: 0
    .max_block_size: 1
    .name:           gate_tail64
    .private_memory_size: 0
    .shared_memory_size: 12416
    .shared_reg_count: 72
    .slot_reg_count: 4
    .temp_reg_count: 244
    .wave_mode:      0
mtgpu.version:
  - 2
  - 2
...

    .mtgpu_metadata.end
