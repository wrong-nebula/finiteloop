(set-logic QF_BV)
; benchmark generated from python API
(set-info :status unknown)
(declare-fun x2_R () (_ BitVec 64))
(declare-fun x2_L () (_ BitVec 64))
(assert
 (let ((?x586 ((_ extract 0 0) x2_R)))
(let ((?x2348 ((_ extract 0 0) x2_L)))
(and (distinct ?x2348 ?x586) true))))
(check-sat)
