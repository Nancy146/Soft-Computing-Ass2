class FuzzySet:


    def __init__(self, name: str, points):
        self.points = tuple(float(p) for p in points)      
        if len(self.points) not in (3, 4):
            raise ValueError("a fuzzy set needs 3 or 4 points")
        if list(self.points) != sorted(self.points):
            raise ValueError(f"points must be in increasing order, got {self.points}")
        self.name = name

    def _corners(self):

        if len(self.points) == 3:
            a, b, d = self.points
            return a, b, b, d
        return self.points

    def membership(self, x: float) -> float:

        a, b, c, d = self._corners()
        if b <= x <= c:                 
            return 1.0
        if x <= a or x >= d:            
            return 0.0
        if x < b:                       
            return (x - a) / (b - a)
        return (d - x) / (d - c)        

    def centroid(self) -> float:
        return sum(self.points) / len(self.points)

    def __repr__(self) -> str:
        return f"FuzzySet({self.name!r}, {self.points})"
