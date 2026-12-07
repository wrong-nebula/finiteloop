(set-logic QF_BVFP)
; benchmark generated from python API
(set-info :status unknown)
(declare-fun D () (_ BitVec 64))
(declare-fun fpbv_0 () (_ BitVec 64))
(declare-fun q2 () (_ BitVec 64))
(declare-fun fpbv_1 () (_ BitVec 64))
(assert
 (let ((?x8 ((_ to_fp 11 53) D)))
 (let ((?x87 (fp.sqrt roundNearestTiesToEven ?x8)))
 (let (($x92 (= ((_ to_fp 11 53) fpbv_0) ?x87)))
 (=> (not (fp.isNaN ?x87)) $x92)))))
(assert
 (let ((?x8 ((_ to_fp 11 53) D)))
 (let ((?x87 (fp.sqrt roundNearestTiesToEven ?x8)))
 (let (($x89 (fp.isNaN ?x87)))
 (let ((?x166 ((_ extract 63 63) q2)))
 (let ((?x237 (fp.add roundNearestTiesToEven ((_ to_fp 11 53) (concat (bvnot ?x166) ((_ extract 62 0) q2))) (fp.neg ((_ to_fp 11 53) (concat ?x166 (ite $x89 (_ bv9221120237041090560 63) ((_ extract 62 0) fpbv_0))))))))
 (let (($x200 (= ((_ to_fp 11 53) fpbv_1) ?x237)))
 (=> (not (fp.isNaN ?x237)) $x200))))))))
(assert
 (not (fp.isNaN ((_ to_fp 11 53) q2))))
(assert
 (not (fp.isInfinite ((_ to_fp 11 53) q2))))
(assert
 (not (fp.isNaN ((_ to_fp 11 53) D))))
(assert
 (not (fp.isInfinite ((_ to_fp 11 53) D))))
(assert
 (let ((?x8 ((_ to_fp 11 53) D)))
 (fp.gt ?x8 (_ +zero 11 53))))
(assert
 (let ((?x8 ((_ to_fp 11 53) D)))
(let ((?x87 (fp.sqrt roundNearestTiesToEven ?x8)))
(let (($x89 (fp.isNaN ?x87)))
(let ((?x166 ((_ extract 63 63) q2)))
(let ((?x237 (fp.add roundNearestTiesToEven ((_ to_fp 11 53) (concat (bvnot ?x166) ((_ extract 62 0) q2))) (fp.neg ((_ to_fp 11 53) (concat ?x166 (ite $x89 (_ bv9221120237041090560 63) ((_ extract 62 0) fpbv_0))))))))
(let (($x197 (fp.isNaN ?x237)))
(let ((?x185 (ite $x197 (_ bv9221120237041090560 64) fpbv_1)))
(let ((?x193 ((_ extract 63 0) ((_ zero_extend 64) ?x185))))
(let ((?x66 ((_ to_fp 11 53) ?x193)))
(or (fp.eq ?x66 (_ +zero 11 53)) (fp.isNaN ?x66))))))))))))
(check-sat)
