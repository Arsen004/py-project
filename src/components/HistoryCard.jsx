function HistoryCard({ upload }) {
  const formatDate = (dateString) => {
    const date = new Date(dateString);
    return date.toLocaleString();
  };

  const getConfidenceColor = (confidence) => {
    if (confidence >= 0.7) return 'text-green-600';
    if (confidence >= 0.4) return 'text-yellow-600';
    return 'text-red-600';
  };

  return (
    <div className="bg-white shadow rounded-lg p-4 hover:shadow-md transition-shadow">
      <div className="flex justify-between items-start mb-2">
        <h3 className="text-lg font-semibold text-gray-900 capitalize">
          {upload.predicted_class}
        </h3>
        <span className={`text-sm font-medium ${getConfidenceColor(upload.confidence)}`}>
          {(upload.confidence * 100).toFixed(1)}%
        </span>
      </div>
      <p className="text-sm text-gray-600 mb-2">{upload.filename}</p>
      <p className="text-xs text-gray-500">{formatDate(upload.uploaded_at)}</p>
    </div>
  );
}

export default HistoryCard;

