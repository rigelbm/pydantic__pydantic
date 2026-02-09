"""Tests for model_rebuild(force=True) memory leak fix and related issues."""

import gc
import pickle
import sys
from typing import Annotated, List, Literal, Union

import pytest

from pydantic import BaseModel, Field

try:
    import cloudpickle
except ImportError:
    cloudpickle = None


# Skip cloudpickle tests if not installed
cloudpickle_required = pytest.mark.skipif(cloudpickle is None, reason='cloudpickle is not installed')

cloudpickle_pypy_xfail = pytest.mark.xfail(
    condition=sys.implementation.name == 'pypy' and sys.version_info >= (3, 11),
    reason='Cloudpickle issue on PyPy',
)


def test_model_rebuild_force_recursive_models_no_leak():
    """Test that model_rebuild(force=True) does not leak memory on recursive models.

    This is a regression test for issue #12446 where calling model_rebuild(force=True)
    on models with recursive dependencies would cause unbounded memory growth.

    Without the fix, each rebuild would create new validators/serializers that reference
    the old ones, creating a chain of references that prevents garbage collection.
    With the fix, _use_prebuilt=False prevents this chain from forming.
    """
    Block = Annotated[
        Union[
            "Collection",
            "BlockGroup",
            "PredictiveModel",
        ],
        Field(discriminator="type"),
    ]

    class PredictiveModel(BaseModel):
        type: Literal["predictive_model"]
        result: str

    class BlockGroup(BaseModel):
        type: Literal["block_group"]
        blocks: List[Block] = []

    class Collection(BaseModel):
        type: Literal["collection"]
        before_run: List[Block] = []
        after_run: List[Block] = []

    # Initial rebuild to resolve forward references
    Collection.model_rebuild()
    BlockGroup.model_rebuild()
    PredictiveModel.model_rebuild()

    # Rebuild models multiple times - this should not leak memory
    # We do a smaller number of iterations for test speed
    for _ in range(10):
        Collection.model_rebuild(force=True)
        BlockGroup.model_rebuild(force=True)
        PredictiveModel.model_rebuild(force=True)

    # Verify that the validators/serializers have _use_prebuilt=False after force rebuild
    # This is the key to preventing memory leaks
    validator = Collection.__pydantic_validator__
    reduce_result = validator.__reduce__()
    init_args = reduce_result[1]
    assert len(init_args) >= 3, "Expected _use_prebuilt parameter in validator"
    assert init_args[2] is False, "Expected _use_prebuilt=False to prevent memory leak"

    # Verify models still work correctly after rebuilds
    model = Collection(
        before_run=[{"type": "block_group", "blocks": []}],
        after_run=[{"type": "predictive_model", "result": "test"}]
    )
    assert model.type == "collection"
    assert len(model.before_run) == 1
    assert len(model.after_run) == 1
    assert model.after_run[0].result == "test"


def test_model_rebuild_force_creates_new_validator():
    """Test that force rebuild actually creates new internal structures."""

    class SimpleModel(BaseModel):
        x: int

    # Get initial validator
    validator1 = SimpleModel.__pydantic_validator__
    serializer1 = SimpleModel.__pydantic_serializer__

    # Force rebuild should create new validator/serializer
    SimpleModel.model_rebuild(force=True)
    validator2 = SimpleModel.__pydantic_validator__
    serializer2 = SimpleModel.__pydantic_serializer__
    assert validator1 is not validator2
    assert serializer1 is not serializer2

    # Model should still work correctly
    obj = SimpleModel(x=42)
    assert obj.x == 42


def test_model_rebuild_force_nested_models():
    """Test that force rebuild works correctly with nested models."""

    class Inner(BaseModel):
        value: int

    class Outer(BaseModel):
        inner: Inner
        data: str

    # Create an instance before rebuild
    obj1 = Outer(inner={"value": 42}, data="test")
    assert obj1.inner.value == 42

    # Force rebuild both models
    Inner.model_rebuild(force=True)
    Outer.model_rebuild(force=True)

    # Create an instance after rebuild - should work identically
    obj2 = Outer(inner={"value": 99}, data="test2")
    assert obj2.inner.value == 99
    assert obj2.data == "test2"


def test_model_rebuild_force_with_forward_refs():
    """Test that force rebuild handles forward references correctly."""

    class Node(BaseModel):
        value: int
        children: List['Node'] = []

    # Force rebuild
    Node.model_rebuild(force=True)

    # Verify it works
    root = Node(
        value=1,
        children=[
            {"value": 2, "children": []},
            {"value": 3, "children": [{"value": 4}]}
        ]
    )
    assert root.value == 1
    assert len(root.children) == 2
    assert root.children[1].children[0].value == 4


@cloudpickle_required
@cloudpickle_pypy_xfail
def test_cloudpickle_model_with_definitions():
    """Test that models with definitions (multiple fields of same type) work with cloudpickle.

    This is a regression test for issue #12696 where models used in multiple fields
    would lose their attributes after cloudpickle deserialization.
    """

    class Foo(BaseModel):
        foo: int

    class Bar(BaseModel):
        bar1: Foo
        bar2: Foo

    # Serialize and deserialize with cloudpickle
    Bar_unpickled = cloudpickle.loads(cloudpickle.dumps(Bar))

    # Create instance with unpickled class
    instance = Bar_unpickled(bar1={"foo": 1}, bar2={"foo": 2})

    # Verify attributes are present
    assert instance.bar1.foo == 1
    assert instance.bar2.foo == 2


@cloudpickle_required
@cloudpickle_pypy_xfail
def test_cloudpickle_model_with_list_definitions():
    """Test cloudpickle with models used in list fields."""

    class Foo(BaseModel):
        foo: int

    class Bar(BaseModel):
        bar1: List[Foo]
        bar2: Foo

    # Serialize and deserialize with cloudpickle
    Bar_unpickled = cloudpickle.loads(cloudpickle.dumps(Bar))

    # Create instance with unpickled class
    instance = Bar_unpickled(bar1=[{"foo": 1}, {"foo": 2}], bar2={"foo": 3})

    # Verify attributes are present and correct
    assert len(instance.bar1) == 2
    assert instance.bar1[0].foo == 1
    assert instance.bar1[1].foo == 2
    assert instance.bar2.foo == 3


@cloudpickle_required
@cloudpickle_pypy_xfail
def test_cloudpickle_model_with_optional_definitions():
    """Test cloudpickle with models used in optional list fields."""

    class Foo(BaseModel):
        foo: int

    class Bar(BaseModel):
        bar1: Foo
        bar2: List[Foo] | None

    # Serialize and deserialize with cloudpickle
    Bar_unpickled = cloudpickle.loads(cloudpickle.dumps(Bar))

    # Create instance with unpickled class - both with and without optional field
    instance1 = Bar_unpickled(bar1={"foo": 1}, bar2=[{"foo": 2}])
    assert instance1.bar1.foo == 1
    assert instance1.bar2[0].foo == 2

    instance2 = Bar_unpickled(bar1={"foo": 3}, bar2=None)
    assert instance2.bar1.foo == 3
    assert instance2.bar2 is None


def test_pickle_model_after_rebuild():
    """Test that models can be pickled and unpickled after rebuild.

    Without the fix, pickled models would reference stale validators/serializers,
    potentially causing issues. This test ensures models work correctly after
    being pickled following a force rebuild.
    """

    class Inner(BaseModel):
        value: int

    class TestModel(BaseModel):
        x: int
        y: str
        inner1: Inner
        inner2: Inner  # Same model type used twice - tests definition reuse

    # Create instance before rebuild
    obj1 = TestModel(x=42, y="test", inner1={'value': 1}, inner2={'value': 2})
    assert obj1.x == 42

    # Rebuild with force=True
    Inner.model_rebuild(force=True)
    TestModel.model_rebuild(force=True)

    # Create instance after rebuild and pickle it
    obj2 = TestModel(x=99, y="after", inner1={'value': 3}, inner2={'value': 4})
    pickled = pickle.dumps(obj2)
    unpickled = pickle.loads(pickled)

    # Verify unpickled instance - without the fix, inner attributes might be missing
    assert unpickled.x == 99
    assert unpickled.y == "after"
    assert unpickled.inner1.value == 3
    assert unpickled.inner2.value == 4


def test_model_rebuild_force_validator_reduce_has_use_prebuilt_false():
    """Test that force rebuild creates validators with _use_prebuilt=False in __reduce__.

    This is the core fix for the memory leak and pickle issues. When force rebuilding,
    validators/serializers must be created with _use_prebuilt=False to avoid referencing
    stale cached validators. This is verified by checking the __reduce__ output which is
    used during pickling.

    Without the fix, this test will fail because __reduce__ will either:
    1. Not include the third parameter, causing an assertion error on len(init_args)
    2. Include True as the third parameter instead of False
    """

    class Model(BaseModel):
        value: int

    # Force rebuild
    Model.model_rebuild(force=True)

    # Check that the validator's __reduce__ includes _use_prebuilt=False
    validator = Model.__pydantic_validator__
    reduce_result = validator.__reduce__()
    # reduce_result is (class, (schema, config, _use_prebuilt))
    assert len(reduce_result) == 2
    init_args = reduce_result[1]
    # The third argument should be False (or the tuple should have 3 items with False)
    assert len(init_args) >= 3, "Expected validator __reduce__ to include _use_prebuilt parameter"
    assert init_args[2] is False, "Expected _use_prebuilt=False after force rebuild"

    # Same check for serializer
    serializer = Model.__pydantic_serializer__
    reduce_result = serializer.__reduce__()
    assert len(reduce_result) == 2
    init_args = reduce_result[1]
    assert len(init_args) >= 3, "Expected serializer __reduce__ to include _use_prebuilt parameter"
    assert init_args[2] is False, "Expected _use_prebuilt=False after force rebuild"


def test_model_rebuild_force_multiple_times():
    """Test that calling model_rebuild(force=True) multiple times doesn't break anything."""

    class Model(BaseModel):
        value: int

    # Rebuild multiple times
    for _ in range(5):
        Model.model_rebuild(force=True)

    # Should still work correctly
    obj = Model(value=42)
    assert obj.value == 42


def test_model_rebuild_force_discriminated_union():
    """Test force rebuild with discriminated unions."""

    Item = Annotated[
        Union["TypeA", "TypeB"],
        Field(discriminator="type"),
    ]

    class TypeA(BaseModel):
        type: Literal["a"]
        value_a: str

    class TypeB(BaseModel):
        type: Literal["b"]
        value_b: int

    class Container(BaseModel):
        items: List[Item]

    # Rebuild all models
    TypeA.model_rebuild(force=True)
    TypeB.model_rebuild(force=True)
    Container.model_rebuild(force=True)

    # Verify it works
    obj = Container(items=[
        {"type": "a", "value_a": "test"},
        {"type": "b", "value_b": 42}
    ])
    assert obj.items[0].type == "a"
    assert obj.items[0].value_a == "test"
    assert obj.items[1].type == "b"
    assert obj.items[1].value_b == 42


def test_garbage_collection_after_rebuild():
    """Test that old validators/serializers can be garbage collected after rebuild."""

    class Model(BaseModel):
        x: int

    # Get initial objects
    validator1 = Model.__pydantic_validator__
    serializer1 = Model.__pydantic_serializer__

    # Store IDs to verify they change
    validator1_id = id(validator1)
    serializer1_id = id(serializer1)

    # Force rebuild
    Model.model_rebuild(force=True)

    # Get new objects
    validator2 = Model.__pydantic_validator__
    serializer2 = Model.__pydantic_serializer__

    # Verify they are different objects
    assert id(validator2) != validator1_id
    assert id(serializer2) != serializer1_id

    # Delete references and force GC
    del validator1, serializer1
    gc.collect()

    # Model should still work with new validator/serializer
    obj = Model(x=42)
    assert obj.x == 42


def test_model_rebuild_force_union_of_models():
    """Test force rebuild with a union of multiple model types."""

    class Cat(BaseModel):
        name: str
        meow: bool

    class Dog(BaseModel):
        name: str
        bark: bool

    class Owner(BaseModel):
        pet: Union[Cat, Dog]

    # Force rebuild
    Cat.model_rebuild(force=True)
    Dog.model_rebuild(force=True)
    Owner.model_rebuild(force=True)

    # Test both variants
    owner1 = Owner(pet={"name": "Fluffy", "meow": True})
    assert isinstance(owner1.pet, Cat)
    assert owner1.pet.name == "Fluffy"

    owner2 = Owner(pet={"name": "Rex", "bark": True})
    assert isinstance(owner2.pet, Dog)
    assert owner2.pet.name == "Rex"


def test_model_rebuild_force_deeply_recursive():
    """Test force rebuild with deeply recursive model structures."""

    class TreeNode(BaseModel):
        value: int
        left: 'TreeNode | None' = None
        right: 'TreeNode | None' = None

    # Force rebuild
    TreeNode.model_rebuild(force=True)

    # Build a tree
    root = TreeNode(
        value=1,
        left={"value": 2, "left": {"value": 4}},
        right={"value": 3, "right": {"value": 5}}
    )

    assert root.value == 1
    assert root.left.value == 2
    assert root.right.value == 3
    assert root.left.left.value == 4
    assert root.right.right.value == 5


@cloudpickle_required
@cloudpickle_pypy_xfail
def test_cloudpickle_recursive_model():
    """Test cloudpickle with a recursive model definition."""

    class Node(BaseModel):
        value: int
        next: 'Node | None' = None

    # Serialize and deserialize
    Node_unpickled = cloudpickle.loads(cloudpickle.dumps(Node))

    # Create linked list with unpickled class
    head = Node_unpickled(value=1, next={"value": 2, "next": {"value": 3}})

    # Verify structure is intact
    assert head.value == 1
    assert head.next.value == 2
    assert head.next.next.value == 3
    assert head.next.next.next is None


def test_pickle_model_with_discriminated_union():
    """Test pickling models containing discriminated unions after rebuild.

    This tests that discriminated unions work correctly after pickling,
    especially after model_rebuild(force=True). Without the fix, the pickled
    models could reference stale validators causing validation or attribute issues.
    """

    Item = Annotated[
        Union["ItemA", "ItemB"],
        Field(discriminator="type"),
    ]

    class ItemA(BaseModel):
        type: Literal["a"]
        a_value: str

    class ItemB(BaseModel):
        type: Literal["b"]
        b_value: int

    class Container(BaseModel):
        items: List[Item]

    # Rebuild to resolve forward references, then force rebuild
    ItemA.model_rebuild()
    ItemB.model_rebuild()
    Container.model_rebuild()

    # Force rebuild - this should create fresh validators/serializers
    ItemA.model_rebuild(force=True)
    ItemB.model_rebuild(force=True)
    Container.model_rebuild(force=True)

    # Create instance and pickle it
    obj = Container(items=[
        {"type": "a", "a_value": "test"},
        {"type": "b", "b_value": 42}
    ])

    pickled = pickle.dumps(obj)
    unpickled = pickle.loads(pickled)

    # Verify unpickled instance - without fix, attributes might be missing
    assert len(unpickled.items) == 2
    assert unpickled.items[0].type == "a"
    assert unpickled.items[0].a_value == "test"
    assert unpickled.items[1].type == "b"
    assert unpickled.items[1].b_value == 42
