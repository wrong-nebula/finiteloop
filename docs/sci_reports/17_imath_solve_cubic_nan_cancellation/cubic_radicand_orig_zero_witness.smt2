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
 (let ((?x102 (fp.add roundNearestTiesToEven ((_ to_fp 11 53) (ite $x89 (_ bv9221120237041090560 64) fpbv_0)) (fp.neg ((_ to_fp 11 53) q2)))))
 (let (($x106 (= ((_ to_fp 11 53) fpbv_1) ?x102)))
 (=> (not (fp.isNaN ?x102)) $x106)))))))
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
(let ((?x102 (fp.add roundNearestTiesToEven ((_ to_fp 11 53) (ite $x89 (_ bv9221120237041090560 64) fpbv_0)) (fp.neg ((_ to_fp 11 53) q2)))))
(let (($x103 (fp.isNaN ?x102)))
(let ((?x108 (ite $x103 (_ bv9221120237041090560 64) fpbv_1)))
(let ((?x110 ((_ extract 63 0) ((_ zero_extend 64) ?x108))))
(let ((?x85 ((_ to_fp 11 53) ?x110)))
(or (fp.eq ?x85 (_ +zero 11 53)) (fp.isNaN ?x85)))))))))))
(check-sat)
