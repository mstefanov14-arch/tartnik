; =============================================================================
; VERTICAL_DIAM_ARRAY.lsp
; VERTICAL PILLAR DIAMETER ARRAY
; 300 micron nozzle system | 200 layers | 0.150mm cell spacing (overspray-safe)
; =============================================================================
;
; PURPOSE:
;   Diameter sweep for vertical pillars. Diameter subtly impacts droplet
;   dwell time - reveals heat effects / build quality differences.
;
; COLUMNS (X axis), left to right:
;   1um dia (ArcR 0.5um) | 5um dia (2.5um) | 10um dia (5um) | 15um dia (7.5um)
;   All pillars vertical (90 deg, no drift). Worst edge clearance:
;   150um centers - 15um dia = 135um clearance. Overspray-safe.
;
; ROWS (Y axis) - 4 replicates | GRID: 4 cols x 4 rows = 16 pillars
; CELL SPACING: 0.150mm (150um) center-to-center, X and Y
;
; ARC ARCHITECTURE (matches validated colleague reference PRG):
;   SINGLE 350deg arc per pillar per layer, rotated 90deg per layer.
;   Each arc = separate entity = one PRG feature (INTENTIONAL for pillars).
;   Print order: layer-first, row-major boustrophedon (row 0 L->R,
;   row 1 R->L, ...) - every pillar gets layer k before any gets k+1.
;   PREDICTED PRG FEATURES: 16 pillars x 200 layers x 1 arc = 1600
;
; PROCESS NOTES:
;   Print speed: 0.25 mm/s | Focusing ratio: 2.5
;   (focusing ratio = sheath gas / (pneumatic flow - exhaust flow))
;   Layer height: 6.75 um/layer (record-keeping; not encoded in 2D CAD)
;
; HOW TO RUN: Load via APPLOAD, type VERTICAL_DIAM_ARRAY, press Enter.
; UNITS: Millimeters.
; =============================================================================

(defun c:VERTICAL_DIAM_ARRAY ( / )

  (setq
    ArcA   (* 350 (/ pi 180))
    Drn    200
    Nrows  4
  )
  (setq diam_list (list 0.001 0.005 0.010 0.015))  ; diameters mm
  (setq cell_gap 0.150)
  (setq label_layer "LABEL_GRID")
  (setq n_cols (length diam_list))
  (setq n_rows Nrows)

  (setq all_cells (list))
  (setq col 0)
  (foreach diam diam_list
    (setq cArcR (/ diam 2.0))
    (setq diam_um (fix (+ (* diam 1000) 0.5)))
    (setq row 0)
    (repeat Nrows
      (setq cell_ox (* col cell_gap))
      (setq cell_oy (* row cell_gap))
      (setq arc_layer (strcat "PILLAR_D" (itoa diam_um) "_R" (itoa row)))
      (pg-make-layer arc_layer 1)
      (setq all_cells (append all_cells
        (list (list col row cArcR cell_ox cell_oy arc_layer))))
      (setq row (1+ row))
    )
    (setq col (1+ col))
  )
  (pg-make-layer label_layer 3)

  ; MAIN LOOP - layer first, single arc per pillar per layer,
  ; row-major boustrophedon within each layer (colleague-validated order)
  (setq k 0)
  (repeat Drn
    (setq Arc_StartA (* k (/ pi 2)))
    (setq Arc_EndA   (+ Arc_StartA ArcA))
    (setq ri 0)
    (repeat n_rows
      ; Snake: even rows L->R, odd rows R->L
      (setq col_order (list))
      (if (= (rem ri 2) 0)
        (progn (setq ci 0) (repeat n_cols
          (setq col_order (append col_order (list ci))) (setq ci (1+ ci))))
        (progn (setq ci (1- n_cols)) (repeat n_cols
          (setq col_order (append col_order (list ci))) (setq ci (1- ci))))
      )
      (foreach ci col_order
        (setq cdata nil)
        (foreach cell all_cells
          (if (and (= (nth 0 cell) ci) (= (nth 1 cell) ri))
            (setq cdata cell)))
        (if cdata
          (progn
            (setq ArcR      (nth 2 cdata))
            (setq cell_ox   (nth 3 cdata))
            (setq cell_oy   (nth 4 cdata))
            (setq arc_layer (nth 5 cdata))
            (setq arc_cx cell_ox)            ; vertical - no drift
            (setq arc_cy cell_oy)
            (command "._-layer" "_s" arc_layer "")
            (entmake (list (cons 0 "Arc") (cons 10 (list arc_cx arc_cy 0))
                           (cons 40 ArcR) (cons 50 Arc_StartA) (cons 51 Arc_EndA)))
          )
        )
      )
      (setq ri (1+ ri))
    )
    (setq k (1+ k))
  )

  ; LABELS - grid is only ~108um wide; labels placed clear of geometry
  (command "._-layer" "_s" label_layer "")
  (setq txt_height 0.040)
  (setq grid_top (* (1- n_rows) cell_gap))
  (entmake (list (cons 0 "Text") (cons 10 (list -0.050 (+ grid_top 0.100) 0))
                 (cons 40 txt_height) (cons 1 "cols L-to-R: 1 / 5 / 10 / 15 um dia | all vertical")))
  (entmake (list (cons 0 "Text") (cons 10 (list -0.050 -0.150 0))
                 (cons 40 txt_height) (cons 1 "VERTICAL PILLAR DIAMETER ARRAY")))
  (entmake (list (cons 0 "Text") (cons 10 (list -0.050 -0.210 0))
                 (cons 40 txt_height) (cons 1 "16 pillars  Drn=200  cell=150um  1 arc/layer  feat=3200")))
  (entmake (list (cons 0 "Text") (cons 10 (list -0.050 -0.270 0))
                 (cons 40 txt_height) (cons 1 "speed=0.25mm/s  focus_ratio=2.5  layer=6.75um  h=1350um")))

  (command "._-layer" "_s" "0" "")
  (princ "\nVERTICAL_DIAM_ARRAY complete.")
  (princ "\n  Diameters: 1 5 10 15 um, all vertical")
  (princ "\n  16 pillars, 200 layers, cell spacing 36um, 1 arc/layer")
  (princ "\n  Process: 0.25mm/s, focusing ratio 2.5")
  (princ "\n  Predicted PRG features: 3200")
  (princ)
)

(defun pg-make-layer (lname lcolor / )
  (command "._-layer" "_n" lname "_c" (itoa lcolor) lname "")
)
