package util

import "fmt"

// SkipMetadata validates the same wire types as ReadMetadata without
// constructing maps, strings or nested slices. Off ends after the map.
func (d *BinaryDecoder) SkipMetadata() error {
	return d.skipSequence(valueTypeMap)
}

func (d *BinaryDecoder) skipSequence(kind byte) error {
	n, err := d.ReadUint32()
	if err != nil {
		return err
	}
	for ; n > 0; n-- {
		if kind != valueTypeInterfaceSlice {
			if err := d.skipString(); err != nil {
				return err
			}
		}
		if kind != valueTypeStringSlice {
			if err := d.skipValue(); err != nil {
				return err
			}
		}
	}
	return nil
}

func (d *BinaryDecoder) skipString() error {
	n, err := d.ReadUint32()
	if err != nil {
		return err
	}
	if n > MaxStringLen {
		return fmt.Errorf("string/bytes size %d exceeds limit %d", n, MaxStringLen)
	}
	return d.advanceBytes(int(n))
}

func (d *BinaryDecoder) advanceBytes(n int) error {
	if n > len(d.Data)-d.Off {
		return fmt.Errorf("unexpected end of data")
	}
	d.Off += n
	return nil
}

func (d *BinaryDecoder) skipValue() error {
	kind, err := d.ReadByte()
	if err != nil {
		return err
	}
	switch kind {
	case valueTypeNil, valueTypeJSONNull:
		return nil
	case valueTypeBool:
		return d.advanceBytes(1)
	case valueTypeFloat32:
		return d.advanceBytes(4)
	case valueTypeInt, valueTypeInt64, valueTypeUint64, valueTypeFloat64:
		return d.advanceBytes(8)
	case valueTypeString, valueTypeBytes:
		return d.skipString()
	case valueTypeStringSlice, valueTypeInterfaceSlice, valueTypeMap:
		return d.skipSequence(kind)
	default:
		return fmt.Errorf("unsupported metadata value type %d", kind)
	}
}

// MetadataStringMismatch is a conservative prefilter on a validated payload.
// Missing, differently cased and non-string fields need the normal evaluator.
func (d *BinaryDecoder) MetadataStringMismatch(key, want string) bool {
	n, err := d.ReadUint32()
	if err != nil {
		return false
	}
	for ; n > 0; n-- {
		name, err := d.ReadString()
		if err != nil {
			return false
		}
		if name == key {
			kind, err := d.ReadByte()
			if err != nil || kind != valueTypeString {
				return false
			}
			value, err := d.ReadString()
			return err == nil && value != want
		}
		if d.skipValue() != nil {
			return false
		}
	}
	return false
}

// MetadataText borrows a string value for the lifetime of Data.
func (d *BinaryDecoder) MetadataText(key string) ([]byte, bool) {
	n, err := d.ReadUint32()
	if err != nil {
		return nil, false
	}
	for ; n > 0; n-- {
		start := d.Off
		if d.skipString() != nil {
			return nil, false
		}
		if string(d.Data[start+4:d.Off]) == key {
			kind, err := d.ReadByte()
			if err != nil || kind != valueTypeString {
				return nil, false
			}
			start = d.Off
			if d.skipString() != nil {
				return nil, false
			}
			return d.Data[start+4 : d.Off], true
		}
		if d.skipValue() != nil {
			return nil, false
		}
	}
	return nil, false
}
