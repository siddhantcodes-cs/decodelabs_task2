import unittest
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier

class TestClassificationProject(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        iris = load_iris()
        X_train, X_test, y_train, cls.y_test = train_test_split(
            iris.data, iris.target, test_size=0.20,
            random_state=42, stratify=iris.target
        )
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        cls.X_test = scaler.transform(X_test)
        cls.model = KNeighborsClassifier(n_neighbors=5).fit(X_train, y_train)

    def test_dataset_dimensions(self):
        self.assertEqual(load_iris().data.shape, (150, 4))

    def test_three_classes(self):
        self.assertEqual(len(load_iris().target_names), 3)

    def test_test_set_size(self):
        self.assertEqual(len(self.y_test), 30)

    def test_prediction_count(self):
        self.assertEqual(len(self.model.predict(self.X_test)), 30)

    def test_accuracy_threshold(self):
        score = (self.model.predict(self.X_test) == self.y_test).mean()
        self.assertGreaterEqual(score, 0.80)

if __name__ == "__main__":
    unittest.main()
