! Lets Elmer use the wind field computed by OpenFOAM: one "u v" pair per mesh node, in node order.
MODULE WindFile
  USE Types
  IMPLICIT NONE
  REAL(KIND=dp), ALLOCATABLE, SAVE :: wind(:,:)
CONTAINS
  SUBROUTINE LoadWind(n)
    INTEGER, INTENT(IN) :: n
    INTEGER :: i
    IF (ALLOCATED(wind)) RETURN
    ALLOCATE(wind(2,n))
    OPEN(77, FILE='wind.dat', STATUS='OLD')
    DO i = 1, n
      READ(77,*) wind(1,i), wind(2,i)
    END DO
    CLOSE(77)
  END SUBROUTINE
END MODULE

FUNCTION WindX(Model, n, x) RESULT(v)
  USE DefUtils
  USE WindFile
  IMPLICIT NONE
  TYPE(Model_t) :: Model
  INTEGER :: n
  REAL(KIND=dp) :: x, v
  CALL LoadWind(Model % Mesh % NumberOfNodes)
  v = wind(1,n)
END FUNCTION

FUNCTION WindY(Model, n, x) RESULT(v)
  USE DefUtils
  USE WindFile
  IMPLICIT NONE
  TYPE(Model_t) :: Model
  INTEGER :: n
  REAL(KIND=dp) :: x, v
  CALL LoadWind(Model % Mesh % NumberOfNodes)
  v = wind(2,n)
END FUNCTION
