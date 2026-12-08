#include <gtest/gtest.h>
#include <rtabmap/core/LocalGridMaker.h>
#include <rtabmap/core/LocalGrid.h>
#include <rtabmap/core/global_map/OccupancyGrid.h>
#include <rtabmap/core/Parameters.h>
#include <rtabmap/core/util3d_filtering.h>
#include <rtabmap/core/util3d_mapping.h>
#include <rtabmap/core/util3d_transforms.h>
#include <rtabmap/core/Signature.h>
#include <rtabmap/core/LaserScan.h>
#include <rtabmap/utilite/UException.h>
#include <rtabmap/utilite/UDirectory.h>
#include <rtabmap/utilite/UConversion.h>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <pcl/io/pcd_io.h>
#include <algorithm>
#include <iostream>
#include <set>
#include <cmath>
#include <limits>

using namespace rtabmap;

namespace {

static ParametersMap gridParamsForLaser2D()
{
	ParametersMap params;
	params.insert(ParametersPair(Parameters::kGridSensor(), "0"));
	params.insert(ParametersPair(Parameters::kGridCellSize(), "0.1"));
	params.insert(ParametersPair(Parameters::kGridScan2dUnknownSpaceFilled(), "false"));
	return params;
}

static ParametersMap gridParamsFor3DPassthrough()
{
	ParametersMap params;
	params.insert(ParametersPair(Parameters::kGridSensor(), "0"));
	params.insert(ParametersPair(Parameters::kGridCellSize(), "0.1"));
	params.insert(ParametersPair(Parameters::kGrid3D(), "false"));
	params.insert(ParametersPair(Parameters::kGridNormalsSegmentation(), "false"));
	params.insert(ParametersPair(Parameters::kGridPreVoxelFiltering(), "false"));
	params.insert(ParametersPair(Parameters::kGridMinGroundHeight(), "0.0"));
	params.insert(ParametersPair(Parameters::kGridMaxGroundHeight(), "0.1"));
	params.insert(ParametersPair(Parameters::kGridMaxObstacleHeight(), "5.0"));
	params.insert(ParametersPair(Parameters::kGridRayTracing(), "false"));
	return params;
}

static ParametersMap gridParamsForPassthroughSegmentation()
{
	ParametersMap params;
	params.insert(ParametersPair(Parameters::kGridNormalsSegmentation(), "false"));
	params.insert(ParametersPair(Parameters::kGridPreVoxelFiltering(), "false"));
	params.insert(ParametersPair(Parameters::kGridCellSize(), "0.1"));
	return params;
}

static LaserScan laserScan2DHits()
{
	cv::Mat data(1, 3, CV_32FC2);
	data.at<cv::Vec2f>(0, 0) = cv::Vec2f(2.f, 0.f);
	data.at<cv::Vec2f>(0, 1) = cv::Vec2f(2.f, 1.f);
	data.at<cv::Vec2f>(0, 2) = cv::Vec2f(1.5f, 0.5f);
	return LaserScan(
			data,
			LaserScan::kXY,
			0.f,
			5.f,
			-0.5f,
			0.5f,
			0.5f,
			Transform::getIdentity());
}

static LaserScan laserScan3DGroundAndObstacle()
{
	cv::Mat data(1, 4, CV_32FC3);
	data.at<cv::Vec3f>(0, 0) = cv::Vec3f(1.f, 0.f, 0.f);
	data.at<cv::Vec3f>(0, 1) = cv::Vec3f(2.f, 0.f, 0.f);
	data.at<cv::Vec3f>(0, 2) = cv::Vec3f(3.f, 0.f, 0.f);
	data.at<cv::Vec3f>(0, 3) = cv::Vec3f(2.f, 0.f, 0.5f);
	return LaserScan(data, 0, 10.f, LaserScan::kXYZ, Transform::getIdentity());
}

// Single obstacle on +x bore sight (y=0); one scan per obstacle in CreateLocalMap3DRayTracingWithRangeMax.
static LaserScan laserScan3DRayTracingObstacle(float obstacleX, float obstacleZ = 0.4f)
{
	cv::Mat data(1, 1, CV_32FC3);
	data.at<cv::Vec3f>(0, 0) = cv::Vec3f(obstacleX, 0.f, obstacleZ);
	return LaserScan(data, 0, 10.f, LaserScan::kXYZ, Transform::getIdentity());
}

static ParametersMap gridParams3DLaserRayTracing(
		bool rayTracing,
		float rangeMax = 3.f)
{
	ParametersMap params;
	params.insert(ParametersPair(Parameters::kGridSensor(), "0"));
	params.insert(ParametersPair(Parameters::kGridCellSize(), "0.1"));
	params.insert(ParametersPair(Parameters::kGrid3D(), "true"));
	params.insert(ParametersPair(Parameters::kGridRayTracing(), rayTracing ? "true" : "false"));
	params.insert(ParametersPair(Parameters::kGridRangeMax(), uNumber2Str(rangeMax)));
	params.insert(ParametersPair(Parameters::kGridNormalsSegmentation(), "false"));
	params.insert(ParametersPair(Parameters::kGridPreVoxelFiltering(), "false"));
	params.insert(ParametersPair(Parameters::kGridMaxGroundHeight(), "0.15"));
	params.insert(ParametersPair(Parameters::kGridMaxObstacleHeight(), "5.0"));
	return params;
}

static void createLocalMapFrom3DScan(
		const ParametersMap & params,
		const LaserScan & scan,
		cv::Mat & ground,
		cv::Mat & obstacles,
		cv::Mat & empty)
{
	LocalGridMaker maker(params);
	SensorData data;
	data.setLaserScan(scan);
	const Signature node(data);
	cv::Point3f viewPoint;
	maker.createLocalMap(node, ground, obstacles, empty, viewPoint);
}

// Count empty cells in an x interval on the bore sight (y ~= 0).
static int countEmptyCellsInXRange(
		const cv::Mat & empty,
		float xMin,
		float xMax,
		float yTolerance = 0.15f)
{
	if(empty.empty())
	{
		return 0;
	}

	int count = 0;
	if(empty.type() == CV_32FC3)
	{
		for(int i = 0; i < empty.cols; ++i)
		{
			const cv::Vec3f & p = empty.at<cv::Vec3f>(0, i);
			if(p[0] >= xMin && p[0] <= xMax && std::abs(p[1]) <= yTolerance)
			{
				++count;
			}
		}
	}
	else if(empty.type() == CV_32FC2)
	{
		for(int i = 0; i < empty.cols; ++i)
		{
			const cv::Vec2f & p = empty.at<cv::Vec2f>(0, i);
			if(p[0] >= xMin && p[0] <= xMax && std::abs(p[1]) <= yTolerance)
			{
				++count;
			}
		}
	}
	return count;
}

static float maxObstacleX(const cv::Mat & obstacles)
{
	float maxX = -std::numeric_limits<float>::infinity();
	if(obstacles.empty())
	{
		return maxX;
	}
	if(obstacles.type() == CV_32FC3)
	{
		for(int i = 0; i < obstacles.cols; ++i)
		{
			maxX = std::max(maxX, obstacles.at<cv::Vec3f>(0, i)[0]);
		}
	}
	else if(obstacles.type() == CV_32FC2)
	{
		for(int i = 0; i < obstacles.cols; ++i)
		{
			maxX = std::max(maxX, obstacles.at<cv::Vec2f>(0, i)[0]);
		}
	}
	return maxX;
}

static ParametersMap gridParamsForNormalSegmentation(
		float maxObstacleHeight,
		bool flatObstaclesDetected = false)
{
	ParametersMap params;
	params.insert(ParametersPair(Parameters::kGridNormalsSegmentation(), "true"));
	params.insert(ParametersPair(Parameters::kGridPreVoxelFiltering(), "false"));
	params.insert(ParametersPair(Parameters::kGridNormalK(), "10"));
	params.insert(ParametersPair(Parameters::kGridMinClusterSize(), "1"));
	params.insert(ParametersPair(Parameters::kGridClusterRadius(), "0.15"));
	params.insert(ParametersPair(Parameters::kGridMinGroundHeight(), "0.0"));
	params.insert(ParametersPair(Parameters::kGridMaxGroundHeight(), "0.0"));
	params.insert(ParametersPair(Parameters::kGridFlatObstacleDetected(), flatObstaclesDetected?"true":"false"));
	params.insert(ParametersPair(Parameters::kGridMaxObstacleHeight(), uNumber2Str(maxObstacleHeight)));
	return params;
}

static pcl::PointCloud<pcl::PointXYZ>::Ptr planeGrid(
		float z,
		int pointsPerSide,
		float step)
{
	pcl::PointCloud<pcl::PointXYZ>::Ptr cloud(new pcl::PointCloud<pcl::PointXYZ>);
	cloud->reserve(pointsPerSide * pointsPerSide);
	for(int i = 0; i < pointsPerSide; ++i)
	{
		for(int j = 0; j < pointsPerSide; ++j)
		{
			cloud->push_back(pcl::PointXYZ(i * step, j * step, z));
		}
	}
	return cloud;
}

static pcl::PointCloud<pcl::PointXYZ>::Ptr groundAndCeilingCloud()
{
	const int pointsPerSide = 7;
	const float step = 0.08f;
	const float groundZ = 0.f;
	const float ceilingZ = 2.f;

	pcl::PointCloud<pcl::PointXYZ>::Ptr cloud = planeGrid(groundZ, pointsPerSide, step);
	const pcl::PointCloud<pcl::PointXYZ>::Ptr ceiling = planeGrid(ceilingZ, pointsPerSide, step);
	cloud->insert(cloud->end(), ceiling->begin(), ceiling->end());
	return cloud;
}

// Floor grid with a raised horizontal platform (flat obstacle) in one corner.
static pcl::PointCloud<pcl::PointXYZ>::Ptr groundWithFlatStepCloud(
		int & pointsPerSideOut,
		float & stepOut,
		size_t & flatStepPointsOut)
{
	const int pointsPerSide = 7;
	const int flatStepStart = 3;
	const float step = 0.08f;
	const float flatStepZ = 0.25f;

	pcl::PointCloud<pcl::PointXYZ>::Ptr cloud = planeGrid(0.f, pointsPerSide, step);
	size_t flatStepPoints = 0;
	for(int i = flatStepStart; i < pointsPerSide; ++i)
	{
		for(int j = flatStepStart; j < pointsPerSide; ++j)
		{
			cloud->push_back(pcl::PointXYZ(i * step, j * step, flatStepZ));
			++flatStepPoints;
		}
	}

	pointsPerSideOut = pointsPerSide;
	stepOut = step;
	flatStepPointsOut = flatStepPoints;
	return cloud;
}

// Floor grid plus a vertical wall (y = -0.15).
static pcl::PointCloud<pcl::PointXYZ>::Ptr floorWallCloud(
		size_t & floorPointsOut,
		size_t & wallPointsOut,
		size_t * smallObstaclePointsOut = 0)
{
	pcl::PointCloud<pcl::PointXYZ>::Ptr cloud(new pcl::PointCloud<pcl::PointXYZ>);
	const int gridSide = 10;
	const float step = 0.05f;
	size_t floorPoints = 0;
	for(int i = 0; i < gridSide; ++i)
	{
		for(int j = 0; j < gridSide; ++j)
		{
			cloud->push_back(pcl::PointXYZ(step * i, step * j, 0.f));
			++floorPoints;
		}
	}
	size_t wallPoints = 0;
	for(int i = 0; i < gridSide; ++i)
	{
		for(int k = 0; k < gridSide; ++k)
		{
			cloud->push_back(pcl::PointXYZ(step * i, -0.15f, step * k));
			++wallPoints;
		}
	}
	size_t smallObstaclePoints = 0;
	if(smallObstaclePointsOut)
	{
		for(int i = 6; i < gridSide; ++i)
		{
			for(int k = 6; k < gridSide; ++k)
			{
				cloud->push_back(pcl::PointXYZ(step * i, -0.35f, step * k));
				++smallObstaclePoints;
			}
		}
		*smallObstaclePointsOut = smallObstaclePoints;
	}

	floorPointsOut = floorPoints;
	wallPointsOut = wallPoints;
	return cloud;
}

static pcl::PointCloud<pcl::PointXYZ>::Ptr floorWithNoiseOutlierCloud(size_t & floorPointsOut)
{
	size_t wallPoints = 0;
	const pcl::PointCloud<pcl::PointXYZ>::Ptr cloud = floorWallCloud(floorPointsOut, wallPoints);
	cloud->push_back(pcl::PointXYZ(5.f, 5.f, 0.f));
	return cloud;
}

struct SegmentCloudIndices
{
	pcl::PointCloud<pcl::PointXYZ>::Ptr inputCloud; // before segmentation
	pcl::PointCloud<pcl::PointXYZ>::Ptr cloud;      // segmented cloud the indices refer to
	pcl::IndicesPtr ground;
	pcl::IndicesPtr obstacles;
	pcl::IndicesPtr flatObstacles;
};

// Same as runSegmentCloud() but keeps the output indices (and both the input cloud and the
// segmented cloud they refer to) so that the classification of each point can be checked.
static SegmentCloudIndices runSegmentCloudIndices(
		const ParametersMap & params,
		const pcl::PointCloud<pcl::PointXYZ>::Ptr & cloud,
		const cv::Point3f & viewPoint)
{
	const LocalGridMaker maker(params);
	const pcl::IndicesPtr indices(new std::vector<int>);
	SegmentCloudIndices result;
	result.inputCloud = cloud;
	result.cloud = maker.segmentCloud<pcl::PointXYZ>(
			cloud,
			indices,
			Transform::getIdentity(),
			viewPoint,
			result.ground,
			result.obstacles,
			&result.flatObstacles);
	return result;
}

// Colors used by saveSegmentationForVisualValidation().
static const unsigned char kInputColor[3] = {255, 255, 255};       // white
static const unsigned char kGroundColor[3] = {0, 255, 0};          // green
static const unsigned char kObstacleColor[3] = {255, 0, 0};        // red
static const unsigned char kFlatObstacleColor[3] = {255, 165, 0};  // orange
static const unsigned char kUnclassifiedColor[3] = {160, 160, 160};// gray

static void paintIndices(
		const pcl::PointCloud<pcl::PointXYZRGB>::Ptr & cloud,
		const pcl::IndicesPtr & indices,
		const unsigned char color[3])
{
	if(!indices.get())
	{
		return;
	}
	for(size_t i = 0; i < indices->size(); ++i)
	{
		pcl::PointXYZRGB & pt = cloud->at(indices->at(i));
		pt.r = color[0];
		pt.g = color[1];
		pt.b = color[2];
	}
}

// Colored copy of a cloud, all points with the same color.
static pcl::PointCloud<pcl::PointXYZRGB>::Ptr colorizeCloud(
		const pcl::PointCloud<pcl::PointXYZ>::Ptr & cloud,
		const unsigned char color[3])
{
	pcl::PointCloud<pcl::PointXYZRGB>::Ptr out(new pcl::PointCloud<pcl::PointXYZRGB>);
	pcl::copyPointCloud(*cloud, *out);
	pcl::IndicesPtr indices(new std::vector<int>(out->size()));
	for(size_t i = 0; i < indices->size(); ++i)
	{
		indices->at(i) = i;
	}
	paintIndices(out, indices, color);
	return out;
}

// Dumps two clouds for visual validation: <name>_input.pcd, the cloud before segmentation
// in white, and <name>_segmented.pcd, the cloud returned by segmentCloud() colored with
// ground in green, obstacles in red, flat obstacles in orange and unclassified points in
// gray.
//
// Disabled unless RTABMAP_TEST_SAVE_PCD is set, either to an output directory or to "1"
// for "./test_localgridmaker_pcd", e.g.:
//   RTABMAP_TEST_SAVE_PCD=1 ./bin/test_corelib --gtest_filter='LocalGridMakerTest.*RangeMax*'
// then, from that directory:
//   pcl_viewer -ps 5 <name>_segmented.pcd
static void saveSegmentationForVisualValidation(
		const std::string & name,
		const SegmentCloudIndices & result)
{
	const char * env = std::getenv("RTABMAP_TEST_SAVE_PCD");
	if(!env || !env[0] || !result.cloud.get() || result.cloud->empty())
	{
		return;
	}
	std::string dir = env;
	if(dir == "1" || dir == "true" || dir == "on")
	{
		dir = "test_localgridmaker_pcd";
	}
	UDirectory::makeDir(dir);
	const std::string prefix = dir + "/" + name;

	if(result.inputCloud.get() && result.inputCloud->size())
	{
		pcl::io::savePCDFile(prefix + "_input.pcd", *colorizeCloud(result.inputCloud, kInputColor));
	}

	// Flat obstacles painted last: they are a subset of the obstacles.
	const pcl::PointCloud<pcl::PointXYZRGB>::Ptr colored = colorizeCloud(result.cloud, kUnclassifiedColor);
	paintIndices(colored, result.ground, kGroundColor);
	paintIndices(colored, result.obstacles, kObstacleColor);
	paintIndices(colored, result.flatObstacles, kFlatObstacleColor);
	pcl::io::savePCDFile(prefix + "_segmented.pcd", *colored);

	std::cout << "[ SAVED    ] " << prefix << "_{input,segmented}.pcd" << std::endl;
}

static bool hasUniqueIndices(const pcl::IndicesPtr & indices)
{
	std::vector<int> sorted = *indices;
	std::sort(sorted.begin(), sorted.end());
	return std::unique(sorted.begin(), sorted.end()) == sorted.end();
}

static bool areDisjoint(const pcl::IndicesPtr & a, const pcl::IndicesPtr & b)
{
	const std::set<int> setA(a->begin(), a->end());
	for(size_t i = 0; i < b->size(); ++i)
	{
		if(setA.find(b->at(i)) != setA.end())
		{
			return false;
		}
	}
	return true;
}

// Adds a dense block of points, all beyond 3 m from the origin.
static size_t addFarBlock(
		const pcl::PointCloud<pcl::PointXYZ>::Ptr & cloud,
		float x,
		float y,
		float z,
		int pointsPerSide,
		float step)
{
	size_t points = 0;
	for(int i = 0; i < pointsPerSide; ++i)
	{
		for(int j = 0; j < pointsPerSide; ++j)
		{
			cloud->push_back(pcl::PointXYZ(x + step * i, y, z + step * j));
			++points;
		}
	}
	return points;
}

struct SegmentCloudResult
{
	size_t groundCount = 0;
	size_t obstacleCount = 0;
	size_t flatCount = 0;
	size_t returnedCloudSize = 0;
};

static SegmentCloudResult runSegmentCloud(
		const ParametersMap & params,
		const pcl::PointCloud<pcl::PointXYZ>::Ptr & cloud,
		const pcl::IndicesPtr & indicesIn,
		const Transform & pose,
		const cv::Point3f & viewPoint,
		pcl::IndicesPtr * flatObstaclesOut = 0)
{
	const LocalGridMaker maker(params);
	pcl::IndicesPtr indices = indicesIn;
	if(!indices.get())
	{
		indices.reset(new std::vector<int>);
	}
	pcl::IndicesPtr groundIndices;
	pcl::IndicesPtr obstaclesIndices;
	pcl::IndicesPtr flatObstacles;
	const pcl::PointCloud<pcl::PointXYZ>::Ptr returned = maker.segmentCloud<pcl::PointXYZ>(
			cloud,
			indices,
			pose,
			viewPoint,
			groundIndices,
			obstaclesIndices,
			flatObstaclesOut ? &flatObstacles : 0);

	SegmentCloudResult result;
	if(groundIndices.get())
	{
		result.groundCount = groundIndices->size();
	}
	if(obstaclesIndices.get())
	{
		result.obstacleCount = obstaclesIndices->size();
	}
	if(flatObstaclesOut && flatObstacles.get())
	{
		result.flatCount = flatObstacles->size();
		*flatObstaclesOut = flatObstacles;
	}
	result.returnedCloudSize = returned? returned->size() : 0u;
	return result;
}

static void segmentCloudNormals(
		const pcl::PointCloud<pcl::PointXYZ>::Ptr & cloud,
		const cv::Point3f & viewPoint,
		bool flatObstaclesDetected,
		float maxObstacleHeight,
		size_t & groundCount,
		size_t & obstacleCount,
		size_t * flatObstacleCount = 0)
{
	const LocalGridMaker maker(gridParamsForNormalSegmentation(maxObstacleHeight, flatObstaclesDetected));
	pcl::IndicesPtr indices(new std::vector<int>);
	pcl::IndicesPtr groundIndices;
	pcl::IndicesPtr obstaclesIndices;
	pcl::IndicesPtr flatObstacles;

	maker.segmentCloud<pcl::PointXYZ>(
			cloud,
			indices,
			Transform::getIdentity(),
			viewPoint,
			groundIndices,
			obstaclesIndices,
			flatObstacleCount ? &flatObstacles : 0);

	ASSERT_TRUE(groundIndices.get());
	ASSERT_TRUE(obstaclesIndices.get());
	groundCount = groundIndices->size();
	obstacleCount = obstaclesIndices->size();
	if(flatObstacleCount)
	{
		ASSERT_TRUE(flatObstacles.get());
		*flatObstacleCount = flatObstacles->size();
	}
}

static void segmentGroundAndCeiling(
		float maxObstacleHeight,
		size_t & groundCount,
		size_t & obstacleCount)
{
	const int pointsPerSide = 7;
	const float step = 0.08f;
	const cv::Point3f viewPoint(
			(pointsPerSide - 1) * step * 0.5f,
			(pointsPerSide - 1) * step * 0.5f,
			1.f);

	segmentCloudNormals(
			groundAndCeilingCloud(),
			viewPoint,
			false,
			maxObstacleHeight,
			groundCount,
			obstacleCount);
}

} // namespace

TEST(LocalGridMakerTest, DefaultParameters)
{
	const LocalGridMaker maker;
	EXPECT_FLOAT_EQ(maker.getCellSize(), Parameters::defaultGridCellSize());
	EXPECT_TRUE(maker.isGridFromDepth());
	EXPECT_FALSE(maker.isMapFrameProjection());
}

TEST(LocalGridMakerTest, ParseParametersUpdatesAccessors)
{
	ParametersMap params;
	params.insert(ParametersPair(Parameters::kGridCellSize(), "0.2"));
	params.insert(ParametersPair(Parameters::kGridSensor(), "0"));
	params.insert(ParametersPair(Parameters::kGridMapFrameProjection(), "true"));

	LocalGridMaker maker(params);
	EXPECT_FLOAT_EQ(maker.getCellSize(), 0.2f);
	EXPECT_FALSE(maker.isGridFromDepth());
	EXPECT_TRUE(maker.isMapFrameProjection());

	ParametersMap reset;
	reset.insert(ParametersPair(Parameters::kGridCellSize(), uNumber2Str(Parameters::defaultGridCellSize())));
	maker.parseParameters(reset);
	EXPECT_FLOAT_EQ(maker.getCellSize(), Parameters::defaultGridCellSize());
}

TEST(LocalGridMakerTest, ParseParametersRejectsInvalidCellSize)
{
	ParametersMap params;
	params.insert(ParametersPair(Parameters::kGridCellSize(), "0"));
	LocalGridMaker maker;
	ASSERT_THROW(maker.parseParameters(params), UException);
}

TEST(LocalGridMakerTest, CreateLocalMapFrom2DLaserScan)
{
	LocalGridMaker maker(gridParamsForLaser2D());

	SensorData data;
	data.setLaserScan(laserScan2DHits());
	const Signature node(data);

	cv::Mat ground;
	cv::Mat obstacles;
	cv::Mat empty;
	cv::Point3f viewPoint;
	maker.createLocalMap(node, ground, obstacles, empty, viewPoint);

	EXPECT_FALSE(obstacles.empty());
	EXPECT_EQ(obstacles.type(), CV_32FC2);
	EXPECT_GE(obstacles.cols, 3);
}

TEST(LocalGridMakerTest, CreateLocalMapFrom3DScanPassthrough)
{
	const LocalGridMaker maker(gridParamsFor3DPassthrough());
	const LaserScan scan = laserScan3DGroundAndObstacle();

	cv::Mat ground;
	cv::Mat obstacles;
	cv::Mat empty;
	cv::Point3f viewPoint(0.f, 0.f, 0.f);
	maker.createLocalMap(scan, Transform::getIdentity(), ground, obstacles, empty, viewPoint);

	EXPECT_FALSE(ground.empty());
	EXPECT_FALSE(obstacles.empty());
	EXPECT_EQ(ground.cols, 3);
	EXPECT_EQ(obstacles.cols, 1);
	EXPECT_EQ(ground.type(), CV_32FC2);
	EXPECT_EQ(obstacles.type(), CV_32FC2);
}

TEST(LocalGridMakerTest, SegmentCloudSplitsByHeight)
{
	const LocalGridMaker maker(gridParamsFor3DPassthrough());

	pcl::PointCloud<pcl::PointXYZ>::Ptr cloud(new pcl::PointCloud<pcl::PointXYZ>);
	cloud->push_back(pcl::PointXYZ(1.f, 0.f, 0.f));
	cloud->push_back(pcl::PointXYZ(2.f, 0.f, 0.f));
	cloud->push_back(pcl::PointXYZ(3.f, 0.f, 0.f));
	cloud->push_back(pcl::PointXYZ(2.f, 0.f, 0.5f));

	pcl::IndicesPtr indices(new std::vector<int>);
	pcl::IndicesPtr groundIndices;
	pcl::IndicesPtr obstaclesIndices;
	const cv::Point3f viewPoint(0.f, 0.f, 0.f);

	maker.segmentCloud<pcl::PointXYZ>(
			cloud,
			indices,
			Transform::getIdentity(),
			viewPoint,
			groundIndices,
			obstaclesIndices);

	ASSERT_TRUE(groundIndices.get());
	ASSERT_TRUE(obstaclesIndices.get());
	EXPECT_EQ(groundIndices->size(), 3u);
	EXPECT_EQ(obstaclesIndices->size(), 1u);
}

TEST(LocalGridMakerTest, NormalSegmentationGroundAndCeiling)
{
	const size_t expectedPlanePoints = 7u * 7u;
	size_t groundCount = 0;
	size_t obstacleCount = 0;

	segmentGroundAndCeiling(0.f, groundCount, obstacleCount);
	EXPECT_EQ(groundCount, expectedPlanePoints);
	EXPECT_EQ(obstacleCount, expectedPlanePoints);
}

TEST(LocalGridMakerTest, NormalSegmentationMaxObstacleHeightFiltersCeiling)
{
	const size_t expectedPlanePoints = 7u * 7u;
	size_t groundCount = 0;
	size_t obstacleCount = 0;

	// Between ground (z=0) and ceiling (z=2): drop points above 1.5 m before segmentation.
	segmentGroundAndCeiling(1.5f, groundCount, obstacleCount);
	EXPECT_EQ(groundCount, expectedPlanePoints);
	EXPECT_EQ(obstacleCount, 0u);
}

TEST(LocalGridMakerTest, NormalSegmentationFlatObstaclesDisabled)
{
	int pointsPerSide = 0;
	float step = 0.f;
	size_t flatStepPoints = 0;
	const pcl::PointCloud<pcl::PointXYZ>::Ptr cloud = groundWithFlatStepCloud(
			pointsPerSide,
			step,
			flatStepPoints);
	const cv::Point3f viewPoint(
			(pointsPerSide - 1) * step * 0.5f,
			(pointsPerSide - 1) * step * 0.5f,
			2.f);

	size_t groundCount = 0;
	size_t obstacleCount = 0;
	size_t flatCount = 0;
	segmentCloudNormals(cloud, viewPoint, false, 0.f, groundCount, obstacleCount, &flatCount);

	EXPECT_EQ(groundCount, size_t(pointsPerSide * pointsPerSide) + flatStepPoints);
	EXPECT_EQ(flatCount, 0u);
	EXPECT_EQ(obstacleCount, 0u);
}

TEST(LocalGridMakerTest, NormalSegmentationFlatObstaclesDetected)
{
	int pointsPerSide = 0;
	float step = 0.f;
	size_t flatStepPoints = 0;
	const pcl::PointCloud<pcl::PointXYZ>::Ptr cloud = groundWithFlatStepCloud(
			pointsPerSide,
			step,
			flatStepPoints);
	const cv::Point3f viewPoint(
			(pointsPerSide - 1) * step * 0.5f,
			(pointsPerSide - 1) * step * 0.5f,
			2.f);

	size_t groundCount = 0;
	size_t obstacleCount = 0;
	size_t flatCount = 0;
	segmentCloudNormals(cloud, viewPoint, true, 0.f, groundCount, obstacleCount, &flatCount);

	EXPECT_EQ(groundCount, size_t(pointsPerSide * pointsPerSide));
	EXPECT_EQ(flatCount, flatStepPoints);
	EXPECT_EQ(obstacleCount, flatStepPoints);
}

TEST(LocalGridMakerTest, SegmentCloudFootprintRemovesRobotBox)
{
	ParametersMap params = gridParamsFor3DPassthrough();
	params.insert(ParametersPair(Parameters::kGridFootprintLength(), "1.0"));
	params.insert(ParametersPair(Parameters::kGridFootprintWidth(), "1.0"));
	params.insert(ParametersPair(Parameters::kGridFootprintHeight(), "2.0"));

	pcl::PointCloud<pcl::PointXYZ>::Ptr cloud(new pcl::PointCloud<pcl::PointXYZ>);
	cloud->push_back(pcl::PointXYZ(0.f, 0.f, 0.5f));   // inside footprint
	cloud->push_back(pcl::PointXYZ(2.f, 0.f, 0.f));    // outside footprint
	cloud->push_back(pcl::PointXYZ(2.f, 0.f, 0.5f));   // outside footprint (obstacle height)

	const SegmentCloudResult result = runSegmentCloud(
			params,
			cloud,
			pcl::IndicesPtr(new std::vector<int>),
			Transform::getIdentity(),
			cv::Point3f(0.f, 0.f, 0.f));

	EXPECT_EQ(result.groundCount + result.obstacleCount, 2u);
	EXPECT_EQ(result.groundCount, 1u);
	EXPECT_EQ(result.obstacleCount, 1u);
}

TEST(LocalGridMakerTest, SegmentCloudPreVoxelFilteringReducesPoints)
{
	const pcl::PointCloud<pcl::PointXYZ>::Ptr cloud = planeGrid(0.f, 20, 0.05f);
	const pcl::PointCloud<pcl::PointXYZ>::Ptr voxelized = util3d::voxelize(
			cloud,
			pcl::IndicesPtr(new std::vector<int>),
			2.0f);
	ASSERT_LT(voxelized->size(), cloud->size());

	ParametersMap params;
	params.insert(ParametersPair(Parameters::kGridNormalsSegmentation(), "false"));
	params.insert(ParametersPair(Parameters::kGridCellSize(), "2.0"));
	params.insert(ParametersPair(Parameters::kGridMaxGroundHeight(), "10.0"));

	ParametersMap paramsOff = params;
	paramsOff.insert(ParametersPair(Parameters::kGridPreVoxelFiltering(), "false"));
	const SegmentCloudResult withoutVoxel = runSegmentCloud(
			paramsOff,
			cloud,
			pcl::IndicesPtr(new std::vector<int>),
			Transform::getIdentity(),
			cv::Point3f(0.f, 0.f, 2.f));

	ParametersMap paramsOn = params;
	paramsOn.insert(ParametersPair(Parameters::kGridPreVoxelFiltering(), "true"));

	const SegmentCloudResult withVoxel = runSegmentCloud(
			paramsOn,
			cloud,
			pcl::IndicesPtr(new std::vector<int>),
			Transform::getIdentity(),
			cv::Point3f(0.f, 0.f, 2.f));

	EXPECT_EQ(withoutVoxel.returnedCloudSize, cloud->size());
	EXPECT_EQ(withVoxel.returnedCloudSize, voxelized->size());
	EXPECT_LT(withVoxel.returnedCloudSize, cloud->size());
}

TEST(LocalGridMakerTest, SegmentCloudNoiseFilteringRemovesOutlier)
{
	pcl::PointCloud<pcl::PointXYZ>::Ptr cloud(new pcl::PointCloud<pcl::PointXYZ>);
	cloud = planeGrid(0.f, 10, 0.05f);
	const size_t floorPoints = cloud->size();
	cloud->push_back(pcl::PointXYZ(3.f, 3.f, 0.f));

	ParametersMap params = gridParamsForPassthroughSegmentation();
	params.insert(ParametersPair(Parameters::kGridMaxGroundHeight(), "10.0"));
	params.insert(ParametersPair(Parameters::kGridNoiseFilteringRadius(), "0.15"));
	params.insert(ParametersPair(Parameters::kGridNoiseFilteringMinNeighbors(), "5"));

	const SegmentCloudResult withoutNoise = runSegmentCloud(
			gridParamsForPassthroughSegmentation(),
			cloud,
			pcl::IndicesPtr(new std::vector<int>),
			Transform::getIdentity(),
			cv::Point3f(0.25f, 0.25f, 2.f));
	const SegmentCloudResult withNoise = runSegmentCloud(
			params,
			cloud,
			pcl::IndicesPtr(new std::vector<int>),
			Transform::getIdentity(),
			cv::Point3f(0.25f, 0.25f, 2.f));

	EXPECT_EQ(withoutNoise.groundCount, floorPoints + 1u);
	EXPECT_EQ(withNoise.groundCount, floorPoints);
	EXPECT_EQ(withNoise.obstacleCount, 0u);
}

TEST(LocalGridMakerTest, SegmentCloudGroundIsObstacleUsesPassthrough)
{
	ParametersMap params = gridParamsForNormalSegmentation(0.f, false);
	params.insert(ParametersPair(Parameters::kGridGroundIsObstacle(), "true"));

	const int pointsPerSide = 7;
	const float step = 0.08f;
	const cv::Point3f viewPoint(
			(pointsPerSide - 1) * step * 0.5f,
			(pointsPerSide - 1) * step * 0.5f,
			1.f);

	const SegmentCloudResult result = runSegmentCloud(
			params,
			groundAndCeilingCloud(),
			pcl::IndicesPtr(new std::vector<int>),
			Transform::getIdentity(),
			viewPoint);

	// Passthrough with disabled max ground height: all points classified as ground.
	EXPECT_EQ(result.groundCount, 2u * pointsPerSide * pointsPerSide);
	EXPECT_EQ(result.obstacleCount, 0u);
}

TEST(LocalGridMakerTest, SegmentCloudPartialIndices)
{
	ParametersMap params = gridParamsForNormalSegmentation(0.f, false);

	size_t floorPoints = 0;
	size_t wallPoints = 0;
	const pcl::PointCloud<pcl::PointXYZ>::Ptr cloud = floorWallCloud(floorPoints, wallPoints);
	pcl::IndicesPtr subset(new std::vector<int>);
	for(size_t i = 0; i < floorPoints; ++i)
	{
		subset->push_back(int(i));
	}

	const SegmentCloudResult result = runSegmentCloud(
			params,
			cloud,
			subset,
			Transform::getIdentity(),
			cv::Point3f(0.25f, 0.25f, 2.f));

	EXPECT_EQ(result.groundCount, floorPoints);
	EXPECT_EQ(result.obstacleCount, 0u);
}

TEST(LocalGridMakerTest, SegmentCloudMapFrameProjectionWithTiltedPose)
{
	ParametersMap paramsOn;
	paramsOn.insert(ParametersPair(Parameters::kGridMapFrameProjection(), "true"));
	EXPECT_TRUE(LocalGridMaker(paramsOn).isMapFrameProjection());

	ParametersMap paramsOff;
	paramsOff.insert(ParametersPair(Parameters::kGridMapFrameProjection(), "false"));
	EXPECT_FALSE(LocalGridMaker(paramsOff).isMapFrameProjection());

	// pose.z is applied to the cloud transform only when map-frame projection is on.
	ParametersMap segmentOn = gridParamsForPassthroughSegmentation();
	segmentOn.insert(ParametersPair(Parameters::kGridMapFrameProjection(), "true"));
	segmentOn.insert(ParametersPair(Parameters::kGridMaxGroundHeight(), "1.5"));

	ParametersMap segmentOff = gridParamsForPassthroughSegmentation();
	segmentOff.insert(ParametersPair(Parameters::kGridMapFrameProjection(), "false"));
	segmentOff.insert(ParametersPair(Parameters::kGridMaxGroundHeight(), "1.5"));

	pcl::PointCloud<pcl::PointXYZ>::Ptr cloud(new pcl::PointCloud<pcl::PointXYZ>);
	cloud->push_back(pcl::PointXYZ(0.f, 0.f, 0.f));
	const Transform pose(0.f, 0.f, 2.f, 0.f, float(M_PI / 6.f), 0.f);

	const SegmentCloudResult withProjection = runSegmentCloud(
			segmentOn,
			cloud,
			pcl::IndicesPtr(new std::vector<int>),
			pose,
			cv::Point3f(0.f, 0.f, 0.f));
	const SegmentCloudResult withoutProjection = runSegmentCloud(
			segmentOff,
			cloud,
			pcl::IndicesPtr(new std::vector<int>),
			pose,
			cv::Point3f(0.f, 0.f, 0.f));

	EXPECT_NE(withProjection.groundCount, withoutProjection.groundCount);
}

TEST(LocalGridMakerTest, SegmentCloudMaxGroundHeightMergesLowSurfaces)
{
	ParametersMap params = gridParamsForNormalSegmentation(0.f, false);
	params.insert(ParametersPair(Parameters::kGridMaxGroundHeight(), "0.1"));

	int pointsPerSide = 0;
	float step = 0.f;
	size_t flatStepPoints = 0;
	const pcl::PointCloud<pcl::PointXYZ>::Ptr cloud = groundWithFlatStepCloud(
			pointsPerSide,
			step,
			flatStepPoints);
	const cv::Point3f viewPoint(
			(pointsPerSide - 1) * step * 0.5f,
			(pointsPerSide - 1) * step * 0.5f,
			2.f);

	const SegmentCloudResult result = runSegmentCloud(
			params,
			cloud,
			pcl::IndicesPtr(new std::vector<int>),
			Transform::getIdentity(),
			viewPoint);

	EXPECT_EQ(result.groundCount, size_t(pointsPerSide * pointsPerSide) + flatStepPoints);
	EXPECT_EQ(result.obstacleCount, 0u);
}

TEST(LocalGridMakerTest, SegmentCloudMinGroundHeightFiltersLowPoints)
{
	ParametersMap params = gridParamsForPassthroughSegmentation();
	params.insert(ParametersPair(Parameters::kGridMinGroundHeight(), "0.05"));
	params.insert(ParametersPair(Parameters::kGridMaxObstacleHeight(), "0.2"));
	params.insert(ParametersPair(Parameters::kGridMaxGroundHeight(), "0.2"));

	pcl::PointCloud<pcl::PointXYZ>::Ptr cloud(new pcl::PointCloud<pcl::PointXYZ>);
	cloud->push_back(pcl::PointXYZ(1.f, 0.f, 0.f));
	cloud->push_back(pcl::PointXYZ(2.f, 0.f, 0.f));
	cloud->push_back(pcl::PointXYZ(2.f, 0.f, 0.1f));

	const SegmentCloudResult result = runSegmentCloud(
			params,
			cloud,
			pcl::IndicesPtr(new std::vector<int>),
			Transform::getIdentity(),
			cv::Point3f(0.f, 0.f, 0.f));

	EXPECT_EQ(result.groundCount, 1u);
	EXPECT_EQ(result.obstacleCount, 0u);
}

TEST(LocalGridMakerTest, SegmentCloudVerticalWallIsObstacle)
{
	ParametersMap params = gridParamsForNormalSegmentation(0.f, false);

	size_t floorPoints = 0;
	size_t wallPoints = 0;
	const pcl::PointCloud<pcl::PointXYZ>::Ptr cloud = floorWallCloud(floorPoints, wallPoints);

	const SegmentCloudResult result = runSegmentCloud(
			params,
			cloud,
			pcl::IndicesPtr(new std::vector<int>),
			Transform::getIdentity(),
			cv::Point3f(0.25f, 0.25f, 2.f));

	EXPECT_EQ(result.groundCount, floorPoints);
	EXPECT_EQ(result.obstacleCount, wallPoints);
}

TEST(LocalGridMakerTest, SegmentCloudMinClusterSizeFiltersSmallClusters)
{
	// Same layout as Util3dMappingTest.SegmentObstaclesFromGround (minClusterSize=17).
	pcl::PointCloud<pcl::PointXYZ>::Ptr cloud(new pcl::PointCloud<pcl::PointXYZ>);
	for(int i = 0; i < 10; ++i)
	{
		for(int j = 0; j < 10; ++j)
		{
			cloud->push_back(pcl::PointXYZ(0.05f * i, 0.05f * j, 0.01f * i));
		}
	}
	for(int i = 0; i < 10; ++i)
	{
		for(int k = 0; k < 10; ++k)
		{
			if(i > 5 && k > 5)
			{
				cloud->push_back(pcl::PointXYZ(0.05f * i, -0.35f, 0.05f * k));
			}
			cloud->push_back(pcl::PointXYZ(0.05f * i, -0.15f, 0.05f * k));
		}
	}

	pcl::IndicesPtr ground;
	pcl::IndicesPtr obstacles;
	const float angleMax = 20.f * float(M_PI) / 180.f;
	util3d::segmentObstaclesFromGround<pcl::PointXYZ>(
			cloud,
			ground,
			obstacles,
			5,
			angleMax,
			0.1f,
			1,
			false,
			0.f,
			0,
			Eigen::Vector4f(0, 0, 2, 0),
			0.8f);
	const size_t obstaclesMinCluster1 = obstacles->size();

	util3d::segmentObstaclesFromGround<pcl::PointXYZ>(
			cloud,
			ground,
			obstacles,
			5,
			angleMax,
			0.1f,
			17,
			false,
			0.f,
			0,
			Eigen::Vector4f(0, 0, 2, 0),
			0.8f);
	const size_t obstaclesMinCluster17 = obstacles->size();
	ASSERT_GT(obstaclesMinCluster1, obstaclesMinCluster17);

	ParametersMap baseParams = gridParamsForNormalSegmentation(0.f, false);
	baseParams.insert(ParametersPair(Parameters::kGridNormalK(), "5"));
	baseParams.insert(ParametersPair(Parameters::kGridMaxGroundAngle(), "20"));
	baseParams.insert(ParametersPair(Parameters::kIcpPointToPlaneGroundNormalsUp(), "0.8"));
	baseParams.insert(ParametersPair(Parameters::kGridClusterRadius(), "0.1"));
	baseParams.insert(ParametersPair(Parameters::kGridMinClusterSize(), "1"));

	ParametersMap params = baseParams;
	params[Parameters::kGridMinClusterSize()] = "17";

	const SegmentCloudResult withDefault = runSegmentCloud(
			baseParams,
			cloud,
			pcl::IndicesPtr(new std::vector<int>),
			Transform::getIdentity(),
			cv::Point3f(0.f, 0.f, 2.f));
	const SegmentCloudResult withLargeMinCluster = runSegmentCloud(
			params,
			cloud,
			pcl::IndicesPtr(new std::vector<int>),
			Transform::getIdentity(),
			cv::Point3f(0.f, 0.f, 2.f));

	EXPECT_EQ(withDefault.obstacleCount, obstaclesMinCluster1);
	EXPECT_EQ(withLargeMinCluster.obstacleCount, obstaclesMinCluster17);
}

TEST(LocalGridMakerTest, SegmentCloudEmptyInput)
{
	const SegmentCloudResult result = runSegmentCloud(
			gridParamsForPassthroughSegmentation(),
			pcl::PointCloud<pcl::PointXYZ>::Ptr(new pcl::PointCloud<pcl::PointXYZ>),
			pcl::IndicesPtr(new std::vector<int>),
			Transform::getIdentity(),
			cv::Point3f(0.f, 0.f, 0.f));

	EXPECT_EQ(result.returnedCloudSize, 0u);
	EXPECT_EQ(result.groundCount, 0u);
	EXPECT_EQ(result.obstacleCount, 0u);
}

TEST(LocalGridMakerTest, SegmentCloudNoPointsAfterFootprintCrop)
{
	ParametersMap params = gridParamsForPassthroughSegmentation();
	params.insert(ParametersPair(Parameters::kGridFootprintLength(), "2.0"));
	params.insert(ParametersPair(Parameters::kGridFootprintWidth(), "2.0"));
	params.insert(ParametersPair(Parameters::kGridFootprintHeight(), "2.0"));
	params.insert(ParametersPair(Parameters::kGridMaxGroundHeight(), "10.0"));

	pcl::PointCloud<pcl::PointXYZ>::Ptr cloud(new pcl::PointCloud<pcl::PointXYZ>);
	cloud->push_back(pcl::PointXYZ(0.f, 0.f, 0.f));
	cloud->push_back(pcl::PointXYZ(0.5f, 0.f, 0.f));

	const SegmentCloudResult result = runSegmentCloud(
			params,
			cloud,
			pcl::IndicesPtr(new std::vector<int>),
			Transform::getIdentity(),
			cv::Point3f(0.f, 0.f, 0.f));

	EXPECT_EQ(result.groundCount, 0u);
	EXPECT_EQ(result.obstacleCount, 0u);
}

TEST(LocalGridMakerTest, SegmentCloudRangeMaxPreservesFarPointsDuringNoiseFilter)
{
	ParametersMap params = gridParamsForNormalSegmentation(0.f, false);
	params.insert(ParametersPair(Parameters::kGridNoiseFilteringRadius(), "0.12"));
	params.insert(ParametersPair(Parameters::kGridNoiseFilteringMinNeighbors(), "5"));
	params.insert(ParametersPair(Parameters::kGridRangeMax(), "3.0"));

	size_t floorPoints = 0;
	const pcl::PointCloud<pcl::PointXYZ>::Ptr cloud = floorWithNoiseOutlierCloud(floorPoints);

	const SegmentCloudResult result = runSegmentCloud(
			params,
			cloud,
			pcl::IndicesPtr(new std::vector<int>),
			Transform::getIdentity(),
			cv::Point3f(0.25f, 0.25f, 2.f));

	// Far outlier kept because it is beyond rangeMax (not noise-filtered).
	EXPECT_EQ(result.groundCount, floorPoints + 1u);
	EXPECT_GT(result.obstacleCount, 0u);
}

// Regression tests: when all points of a category are beyond Grid/RangeMax, the "close"
// subset handed to util3d::radiusFiltering() is empty, which means "filter the whole
// cloud" for that function. Each category must then keep only its own far points.
TEST(LocalGridMakerTest, SegmentCloudRangeMaxAllObstaclesFarKeepsClassification)
{
	ParametersMap params = gridParamsForPassthroughSegmentation();
	params.insert(ParametersPair(Parameters::kGridMaxGroundHeight(), "0.05"));
	params.insert(ParametersPair(Parameters::kGridMaxObstacleHeight(), "5.0"));
	params.insert(ParametersPair(Parameters::kGridNoiseFilteringRadius(), "0.1"));
	params.insert(ParametersPair(Parameters::kGridNoiseFilteringMinNeighbors(), "3"));
	params.insert(ParametersPair(Parameters::kGridRangeMax(), "3.0"));

	// Ground closer than rangeMax, all obstacles beyond it, plus an isolated obstacle point
	// beyond rangeMax (kept) and an isolated ground point closer than rangeMax (removed by
	// the noise filtering).
	const pcl::PointCloud<pcl::PointXYZ>::Ptr cloud = planeGrid(0.f, 10, 0.05f);
	const size_t groundPoints = cloud->size();
	const size_t obstaclePoints = addFarBlock(cloud, 4.f, 0.f, 0.2f, 5, 0.05f) + 1u;
	cloud->push_back(pcl::PointXYZ(6.f, 0.f, 0.4f));
	cloud->push_back(pcl::PointXYZ(1.f, 1.f, 0.f));

	const SegmentCloudIndices result = runSegmentCloudIndices(params, cloud, cv::Point3f(0.25f, 0.25f, 2.f));
	saveSegmentationForVisualValidation("SegmentCloudRangeMaxAllObstaclesFar", result);

	ASSERT_TRUE(result.ground.get());
	ASSERT_TRUE(result.obstacles.get());
	EXPECT_TRUE(hasUniqueIndices(result.obstacles));
	EXPECT_TRUE(areDisjoint(result.ground, result.obstacles));
	// All far obstacles kept as-is (isolated one included), without any ground point.
	EXPECT_EQ(result.obstacles->size(), obstaclePoints);
	for(size_t i = 0; i < result.obstacles->size(); ++i)
	{
		const pcl::PointXYZ & pt = result.cloud->at(result.obstacles->at(i));
		EXPECT_GE(pt.x, 4.f);
		EXPECT_GE(pt.z, 0.2f);
	}
	// Isolated ground point closer than rangeMax removed by the noise filtering.
	EXPECT_EQ(result.ground->size(), groundPoints);
	for(size_t i = 0; i < result.ground->size(); ++i)
	{
		const pcl::PointXYZ & pt = result.cloud->at(result.ground->at(i));
		EXPECT_LE(pt.x, 0.5f);
		EXPECT_FLOAT_EQ(pt.z, 0.f);
	}
}

TEST(LocalGridMakerTest, SegmentCloudRangeMaxAllGroundFarKeepsClassification)
{
	ParametersMap params = gridParamsForPassthroughSegmentation();
	params.insert(ParametersPair(Parameters::kGridMaxGroundHeight(), "0.05"));
	params.insert(ParametersPair(Parameters::kGridMaxObstacleHeight(), "5.0"));
	params.insert(ParametersPair(Parameters::kGridNoiseFilteringRadius(), "0.1"));
	params.insert(ParametersPair(Parameters::kGridNoiseFilteringMinNeighbors(), "3"));
	params.insert(ParametersPair(Parameters::kGridRangeMax(), "3.0"));

	// All ground beyond rangeMax, obstacles closer than it.
	const pcl::PointCloud<pcl::PointXYZ>::Ptr cloud(new pcl::PointCloud<pcl::PointXYZ>);
	size_t groundPoints = 0;
	for(int i = 0; i < 10; ++i)
	{
		for(int j = 0; j < 10; ++j)
		{
			cloud->push_back(pcl::PointXYZ(4.f + 0.05f * i, 0.05f * j, 0.f));
			++groundPoints;
		}
	}
	const pcl::PointCloud<pcl::PointXYZ>::Ptr obstacles = planeGrid(0.5f, 10, 0.05f);
	const size_t obstaclePoints = obstacles->size();
	cloud->insert(cloud->end(), obstacles->begin(), obstacles->end());
	// Isolated ground point beyond rangeMax (kept) and isolated obstacle point closer than
	// rangeMax (removed by the noise filtering).
	cloud->push_back(pcl::PointXYZ(6.f, 0.f, 0.f));
	cloud->push_back(pcl::PointXYZ(1.f, 1.f, 0.6f));

	const SegmentCloudIndices result = runSegmentCloudIndices(params, cloud, cv::Point3f(0.25f, 0.25f, 2.f));
	saveSegmentationForVisualValidation("SegmentCloudRangeMaxAllGroundFar", result);

	ASSERT_TRUE(result.ground.get());
	ASSERT_TRUE(result.obstacles.get());
	EXPECT_TRUE(hasUniqueIndices(result.ground));
	EXPECT_TRUE(areDisjoint(result.ground, result.obstacles));
	// All far ground points kept as-is (isolated one included), without any obstacle point.
	EXPECT_EQ(result.ground->size(), groundPoints + 1u);
	for(size_t i = 0; i < result.ground->size(); ++i)
	{
		const pcl::PointXYZ & pt = result.cloud->at(result.ground->at(i));
		EXPECT_GE(pt.x, 4.f);
		EXPECT_FLOAT_EQ(pt.z, 0.f);
	}
	// Isolated obstacle point closer than rangeMax removed by the noise filtering.
	EXPECT_EQ(result.obstacles->size(), obstaclePoints);
	for(size_t i = 0; i < result.obstacles->size(); ++i)
	{
		EXPECT_FLOAT_EQ(result.cloud->at(result.obstacles->at(i)).z, 0.5f);
	}
}

TEST(LocalGridMakerTest, SegmentCloudRangeMaxAllFlatObstaclesFarKeepsClassification)
{
	ParametersMap params = gridParamsForNormalSegmentation(0.f, true);
	params.insert(ParametersPair(Parameters::kGridNoiseFilteringRadius(), "0.1"));
	params.insert(ParametersPair(Parameters::kGridNoiseFilteringMinNeighbors(), "3"));
	params.insert(ParametersPair(Parameters::kGridRangeMax(), "3.0"));

	// Ground closer than rangeMax, flat obstacle (raised horizontal surface) beyond it, plus
	// an isolated ground point closer than rangeMax that the noise filtering must remove.
	// The flat obstacle is sampled at 0.12 m, coarser than the noise filtering radius, and an
	// isolated flat obstacle point is added farther away (its own cluster, at the same height
	// so that its normal stays up): noise filtering would remove all those points if it was
	// applied beyond rangeMax.
	const pcl::PointCloud<pcl::PointXYZ>::Ptr cloud = planeGrid(0.f, 10, 0.05f);
	const size_t groundPoints = cloud->size();
	cloud->push_back(pcl::PointXYZ(1.f, 1.f, 0.f));
	const float flatObstacleZ = 0.25f;
	size_t flatObstaclePoints = 0;
	for(int i = 0; i < 6; ++i)
	{
		for(int j = 0; j < 6; ++j)
		{
			cloud->push_back(pcl::PointXYZ(4.f + 0.12f * i, 0.12f * j, flatObstacleZ));
			++flatObstaclePoints;
		}
	}
	cloud->push_back(pcl::PointXYZ(6.f, 0.f, flatObstacleZ));
	++flatObstaclePoints;

	const SegmentCloudIndices result = runSegmentCloudIndices(params, cloud, cv::Point3f(0.25f, 0.25f, 2.f));
	saveSegmentationForVisualValidation("SegmentCloudRangeMaxAllFlatObstaclesFar", result);

	ASSERT_TRUE(result.ground.get());
	ASSERT_TRUE(result.flatObstacles.get());
	EXPECT_TRUE(hasUniqueIndices(result.flatObstacles));
	EXPECT_TRUE(areDisjoint(result.ground, result.flatObstacles));
	// All far flat obstacles kept as-is (isolated one included), without any ground point.
	// Flat obstacles are also reported as obstacles (NormalSegmentationFlatObstaclesDetected).
	EXPECT_EQ(result.flatObstacles->size(), flatObstaclePoints);
	EXPECT_EQ(result.obstacles->size(), flatObstaclePoints);
	for(size_t i = 0; i < result.flatObstacles->size(); ++i)
	{
		const pcl::PointXYZ & pt = result.cloud->at(result.flatObstacles->at(i));
		EXPECT_GE(pt.x, 4.f);
		EXPECT_FLOAT_EQ(pt.z, flatObstacleZ);
	}
	// Isolated ground point closer than rangeMax removed by the noise filtering.
	EXPECT_EQ(result.ground->size(), groundPoints);
	for(size_t i = 0; i < result.ground->size(); ++i)
	{
		const pcl::PointXYZ & pt = result.cloud->at(result.ground->at(i));
		EXPECT_LE(pt.x, 0.5f);
		EXPECT_FLOAT_EQ(pt.z, 0.f);
	}
}

// Single scene exercising the Grid/RangeMax + noise filtering interaction, with normals
// segmentation and flat obstacle detection (x right, z up, | = rangeMax at 3 m):
//
//   z                                                 flat obstacles (0.12 m sampling)
//  1.2 |                    o isolated obstacle           . . . . . .      . isolated
//      |                    |                                                 (x=7)
// 0.45 |                    # wall (y=4, x=0..0.45)     x=5.0..5.6, z=0.25
//    0 |####  . isolated ground (x=1)      |
//      +----------------------------------------------------------------------> x, y
//       0    1                             3
//
// The near ground has an isolated point that the noise filtering must remove, while the
// obstacles and the flat obstacles are entirely beyond rangeMax: their "close" subset is
// empty, which means "filter the whole cloud" for util3d::radiusFiltering(). Both the
// isolated far points and the flat obstacles, sampled coarser than the noise filtering
// radius, would disappear if the filtering was applied to them.
static pcl::PointCloud<pcl::PointXYZ>::Ptr rangeMaxSceneCloud(
		size_t & groundPointsOut,
		size_t & obstaclePointsOut,
		size_t & flatObstaclePointsOut)
{
	// Near dense floor (ground) and an isolated ground point, both closer than rangeMax. The
	// floor starts at 0.1 m so that no point sits on the origin, where it would be closer
	// than any range max.
	const pcl::PointCloud<pcl::PointXYZ>::Ptr cloud(new pcl::PointCloud<pcl::PointXYZ>);
	size_t groundPoints = 0;
	for(int i = 0; i < 10; ++i)
	{
		for(int j = 0; j < 10; ++j)
		{
			cloud->push_back(pcl::PointXYZ(0.1f + 0.05f * i, 0.1f + 0.05f * j, 0.f));
			++groundPoints;
		}
	}
	groundPointsOut = groundPoints;
	cloud->push_back(pcl::PointXYZ(1.f, 1.f, 0.f));

	// Far vertical wall (obstacles) and an isolated point above it, in the same plane so
	// that its normal stays horizontal.
	size_t obstaclePoints = 0;
	for(int i = 0; i < 10; ++i)
	{
		for(int k = 0; k < 10; ++k)
		{
			cloud->push_back(pcl::PointXYZ(0.05f * i, 4.f, 0.05f * k));
			++obstaclePoints;
		}
	}
	cloud->push_back(pcl::PointXYZ(0.2f, 4.f, 1.2f));
	++obstaclePoints;

	// Far raised horizontal surface (flat obstacles) sampled at 0.12 m, coarser than the
	// noise filtering radius but finer than the cluster radius, and an isolated point at the
	// same height so that its normal stays up.
	size_t flatObstaclePoints = 0;
	for(int i = 0; i < 6; ++i)
	{
		for(int j = 0; j < 6; ++j)
		{
			cloud->push_back(pcl::PointXYZ(5.f + 0.12f * i, 0.12f * j, 0.25f));
			++flatObstaclePoints;
		}
	}
	cloud->push_back(pcl::PointXYZ(7.f, 0.f, 0.25f));
	++flatObstaclePoints;

	// Flat obstacles are also reported as obstacles (NormalSegmentationFlatObstaclesDetected).
	obstaclePointsOut = obstaclePoints + flatObstaclePoints;
	flatObstaclePointsOut = flatObstaclePoints;
	return cloud;
}

static float rangeFromOrigin(const pcl::PointXYZ & pt)
{
	return std::sqrt(pt.x * pt.x + pt.y * pt.y + pt.z * pt.z);
}

TEST(LocalGridMakerTest, SegmentCloudRangeMaxNoiseFilteringKeepsClassification)
{
	ParametersMap params = gridParamsForNormalSegmentation(0.f, true);
	params.insert(ParametersPair(Parameters::kGridNoiseFilteringRadius(), "0.1"));
	params.insert(ParametersPair(Parameters::kGridNoiseFilteringMinNeighbors(), "3"));
	params.insert(ParametersPair(Parameters::kGridRangeMax(), "3.0"));

	size_t groundPoints = 0;
	size_t obstaclePoints = 0;
	size_t flatObstaclePoints = 0;
	const pcl::PointCloud<pcl::PointXYZ>::Ptr cloud = rangeMaxSceneCloud(
			groundPoints,
			obstaclePoints,
			flatObstaclePoints);

	const SegmentCloudIndices result = runSegmentCloudIndices(params, cloud, cv::Point3f(0.25f, 0.25f, 2.f));
	saveSegmentationForVisualValidation("SegmentCloudRangeMaxNoiseFiltering", result);

	ASSERT_TRUE(result.ground.get());
	ASSERT_TRUE(result.obstacles.get());
	ASSERT_TRUE(result.flatObstacles.get());
	EXPECT_TRUE(hasUniqueIndices(result.ground));
	EXPECT_TRUE(hasUniqueIndices(result.obstacles));
	EXPECT_TRUE(hasUniqueIndices(result.flatObstacles));
	EXPECT_TRUE(areDisjoint(result.ground, result.obstacles));
	EXPECT_TRUE(areDisjoint(result.ground, result.flatObstacles));

	// Isolated ground point closer than rangeMax removed by the noise filtering.
	EXPECT_EQ(result.ground->size(), groundPoints);
	for(size_t i = 0; i < result.ground->size(); ++i)
	{
		const pcl::PointXYZ & pt = result.cloud->at(result.ground->at(i));
		EXPECT_LE(rangeFromOrigin(pt), 3.f);
		EXPECT_LE(pt.x, 0.6f);
		EXPECT_FLOAT_EQ(pt.z, 0.f);
	}
	// All far obstacles kept as-is (isolated one included), without any ground point.
	EXPECT_EQ(result.obstacles->size(), obstaclePoints);
	for(size_t i = 0; i < result.obstacles->size(); ++i)
	{
		EXPECT_GT(rangeFromOrigin(result.cloud->at(result.obstacles->at(i))), 3.f);
	}
	// Same for the flat obstacles, all beyond rangeMax too.
	EXPECT_EQ(result.flatObstacles->size(), flatObstaclePoints);
	for(size_t i = 0; i < result.flatObstacles->size(); ++i)
	{
		const pcl::PointXYZ & pt = result.cloud->at(result.flatObstacles->at(i));
		EXPECT_GT(rangeFromOrigin(pt), 3.f);
		EXPECT_FLOAT_EQ(pt.z, 0.25f);
	}

	// Same scene with a rangeMax closer than the closest point: the three categories are then
	// all entirely beyond it, so the segmentation must be the same as without noise filtering.
	ParametersMap allFarParams = params;
	allFarParams[Parameters::kGridRangeMax()] = "0.1";
	ParametersMap referenceParams = allFarParams;
	referenceParams[Parameters::kGridNoiseFilteringRadius()] = "0.0";

	const SegmentCloudIndices allFar = runSegmentCloudIndices(allFarParams, cloud, cv::Point3f(0.25f, 0.25f, 2.f));
	const SegmentCloudIndices reference = runSegmentCloudIndices(referenceParams, cloud, cv::Point3f(0.25f, 0.25f, 2.f));
	saveSegmentationForVisualValidation("SegmentCloudRangeMaxNoiseFilteringAllFar", allFar);

	ASSERT_TRUE(reference.ground.get() && reference.obstacles.get() && reference.flatObstacles.get());
	EXPECT_EQ(allFar.ground->size(), reference.ground->size());
	EXPECT_EQ(allFar.obstacles->size(), reference.obstacles->size());
	EXPECT_EQ(allFar.flatObstacles->size(), reference.flatObstacles->size());
	// Isolated ground point now beyond rangeMax, so it is kept as well.
	EXPECT_EQ(allFar.ground->size(), groundPoints + 1u);
	EXPECT_EQ(allFar.obstacles->size(), obstaclePoints);
	EXPECT_EQ(allFar.flatObstacles->size(), flatObstaclePoints);
}

// Grid/3D + Grid/RayTracing + OctoMap (2D ray tracing: Util3dMappingTest).
// One obstacle per scan on +x (y=0, z=0.4): near x=2 m, far x=4.5 m (separate point clouds).
//
// Side view (x right, z up). o = sensor, # = obstacle, ~ = empty cells, | = RangeMax.
//         0   2 |3|  4.5
//
// Expected empty-cell counts (Grid/CellSize=0.1, bore sight y~=0):
//   | Scan | RangeMax | x interval   | Empty cells |
//   |------|----------|--------------|-------------|
//   | Near | 3        | [0.1, 1.9]   | 21          |
//   | Far  | 3        | [0.1, 2.9]   | 30          |
//   | Far  | 3        | [3.15, 4.4]  | 0           |
//   | Far  | 5.5      | [3.15, 4.4]  | 13          |
//   | Far  | 5.5      | past x=3.2   | 13          |
TEST(LocalGridMakerTest, CreateLocalMap3DRayTracingWithRangeMax)
{
#ifndef RTABMAP_OCTOMAP
	GTEST_SKIP() << "OctoMap support required for 3D ray tracing.";
#endif

	const float rangeMax = 3.f;
	const float nearObstacleX = 2.f;
	const float farObstacleX = 4.5f;
	const float gapXMin = rangeMax + 0.15f;
	const float gapXMax = farObstacleX - 0.1f;
	const float yTolerance = 0.15f;
	const int nearRayEmpty = 21;
	const int farRayEmptyBeforeClip = 30;
	const int gapEmptyShort = 0;
	const int gapEmptyLong = 13;
	const int beyondRangeEmptyLong = 13;

	const LaserScan nearScan = laserScan3DRayTracingObstacle(nearObstacleX);
	const LaserScan farScan = laserScan3DRayTracingObstacle(farObstacleX);

	cv::Mat ground;
	cv::Mat obstacles;
	cv::Mat empty;

	// RayTracing=false: no empty layer.
	createLocalMapFrom3DScan(
			gridParams3DLaserRayTracing(false, rangeMax),
			nearScan,
			ground,
			obstacles,
			empty);
	EXPECT_TRUE(empty.empty());

	// Near obstacle: free cells along the ray before the hit.
	cv::Mat emptyNear;
	createLocalMapFrom3DScan(
			gridParams3DLaserRayTracing(true, rangeMax),
			nearScan,
			ground,
			obstacles,
			emptyNear);
	ASSERT_FALSE(emptyNear.empty());
	EXPECT_EQ(emptyNear.type(), CV_32FC3);
	EXPECT_EQ(nearRayEmpty,
			countEmptyCellsInXRange(emptyNear, 0.1f, nearObstacleX - 0.1f, yTolerance));

	// Far obstacle, RangeMax=3: ray stops at |; no ~ in gap; hit still in obstacles.
	cv::Mat emptyFarShort;
	createLocalMapFrom3DScan(
			gridParams3DLaserRayTracing(true, rangeMax),
			farScan,
			ground,
			obstacles,
			emptyFarShort);
	ASSERT_FALSE(emptyFarShort.empty());
	EXPECT_EQ(farRayEmptyBeforeClip,
			countEmptyCellsInXRange(emptyFarShort, 0.1f, rangeMax - 0.1f, yTolerance));
	EXPECT_EQ(gapEmptyShort,
			countEmptyCellsInXRange(emptyFarShort, gapXMin, gapXMax, yTolerance));
	EXPECT_EQ(gapEmptyShort,
			countEmptyCellsInXRange(emptyFarShort, rangeMax + 0.2f, 10.f, yTolerance));

	// Far obstacle, RangeMax>4.5: ~ along the ray in the gap and past x=3.2.
	cv::Mat emptyFarLong;
	createLocalMapFrom3DScan(
			gridParams3DLaserRayTracing(true, farObstacleX + 1.f),
			farScan,
			ground,
			obstacles,
			emptyFarLong);
	ASSERT_FALSE(emptyFarLong.empty());
	EXPECT_EQ(gapEmptyLong,
			countEmptyCellsInXRange(emptyFarLong, gapXMin, gapXMax, yTolerance));
	EXPECT_EQ(beyondRangeEmptyLong,
			countEmptyCellsInXRange(emptyFarLong, rangeMax + 0.2f, 10.f, yTolerance));
	// Ray reaches the hit: obstacle cell at x=4.5 (scan not range-filtered when ray tracing is on).
	EXPECT_FLOAT_EQ(farObstacleX, maxObstacleX(obstacles));
}

TEST(LocalGridMakerTest, SegmentCloudPointNormalType)
{
	ParametersMap params = gridParamsFor3DPassthrough();

	pcl::PointCloud<pcl::PointNormal>::Ptr cloud(new pcl::PointCloud<pcl::PointNormal>);
	pcl::PointNormal p;
	p.x = 1.f; p.y = 0.f; p.z = 0.f;
	p.normal_x = 0.f; p.normal_y = 0.f; p.normal_z = 1.f;
	cloud->push_back(p);
	p.x = 2.f; p.z = 0.5f;
	cloud->push_back(p);
	p.x = 2.f; p.z = 0.f;
	cloud->push_back(p);

	const LocalGridMaker maker(params);
	pcl::IndicesPtr indices(new std::vector<int>);
	pcl::IndicesPtr groundIndices;
	pcl::IndicesPtr obstaclesIndices;
	const pcl::PointCloud<pcl::PointNormal>::Ptr returned = maker.segmentCloud<pcl::PointNormal>(
			cloud,
			indices,
			Transform::getIdentity(),
			cv::Point3f(0.f, 0.f, 0.f),
			groundIndices,
			obstaclesIndices);

	ASSERT_TRUE(returned.get());
	ASSERT_TRUE(groundIndices.get());
	ASSERT_TRUE(obstaclesIndices.get());
	EXPECT_EQ(returned->size(), 3u);
	EXPECT_EQ(groundIndices->size(), 2u);
	EXPECT_EQ(obstaclesIndices->size(), 1u);
}

// Grid/SemanticSegmentation: the ground mask's 0 is ground at any height (a ramp), 1-127 an obstacle
// up to Grid/MaxObstacleHeight (above it the robot passes under), 128-255 left out.
TEST(LocalGridMakerTest, GroundFromTheLabelsNotHeights)
{
	ParametersMap params;
	params.insert(ParametersPair(Parameters::kGridCellSize(), "0.1"));
	params.insert(ParametersPair(Parameters::kGridRangeMax(), "5"));
	params.insert(ParametersPair(Parameters::kGridMaxGroundHeight(), "0.05"));
	params.insert(ParametersPair(Parameters::kGridMaxObstacleHeight(), "0.5"));
	params.insert(ParametersPair(Parameters::kGridRayTracing(), "false"));
	params.insert(ParametersPair(Parameters::kGrid3D(), "false"));
	params.insert(ParametersPair(Parameters::kGridSemanticSegmentation(), "true"));
	LocalGridMaker maker(params);

	// Rows by height (camera 0.2 m up, looking along x): row 1 is 0.6 m up at x=4.05, row 2
	// 0.2 m up at x=2.05, row 3 on the floor at x=2.05. Columns: y=0.25, 0.05, -0.25.
	const cv::Mat depth = (cv::Mat_<float>(4, 3) <<
			0.0f, 0.0f, 0.0f,
			4.05f, 4.05f, 4.05f,
			2.05f, 2.05f, 2.05f,
			2.05f, 2.05f, 2.05f);
	const cv::Mat floorseg = (cv::Mat_<unsigned char>(4, 3) <<
			255, 255, 255,
			1, 1, 1,       // not floor 0.6 m up: the robot passes under (a table top)
			1, 0, 255,     // not floor 0.2 m up: an obstacle; floor 0.2 m up: a ramp, ground
			255, 255, 255);
	const CameraModel model(10.0, 10.0, 1.0, 2.0,
			Transform(0, 0, 0.2f, 0, 0, 0) * CameraModel::opticalRotation(), 0.0, cv::Size(3, 4));
	SensorData data(cv::Mat(4, 3, CV_8UC3, cv::Scalar::all(0)), depth, model);
	data.setLabels(floorseg);

	cv::Mat ground, obstacles, empty;
	ASSERT_TRUE(maker.createSemanticCells(data, Transform::getIdentity(), ground, obstacles, empty));
	ASSERT_EQ(ground.cols, 1) << "the ramp at 0.2 m is ground";
	EXPECT_NEAR(ground.at<cv::Vec2f>(0)[0], 2.05f, 0.06f);
	EXPECT_NEAR(ground.at<cv::Vec2f>(0)[1], 0.05f, 0.06f);
	ASSERT_EQ(obstacles.cols, 1) << "only the 0.2 m obstacle: the table top is above the robot, 255 is left out";
	EXPECT_NEAR(obstacles.at<cv::Vec2f>(0)[0], 2.05f, 0.06f);
	EXPECT_NEAR(obstacles.at<cv::Vec2f>(0)[1], 0.25f, 0.06f);

	// the same through createLocalMap: no height rule anywhere
	Signature node(data);
	node.setPose(Transform::getIdentity());
	cv::Mat ground2, obstacles2, empty2;
	cv::Point3f viewPoint;
	maker.createLocalMap(node, ground2, obstacles2, empty2, viewPoint);
	EXPECT_EQ(ground2.cols, 1);
	EXPECT_EQ(obstacles2.cols, 1);

	// off: heights decide, and the ramp (0.2 m) is an obstacle
	params[Parameters::kGridSemanticSegmentation()] = "false";
	LocalGridMaker heights(params);
	EXPECT_FALSE(heights.createSemanticCells(data, Transform::getIdentity(), ground, obstacles, empty));
}

namespace {

struct Column
{
	cv::Point2f center;
	float radius;
};

// Where ray from origin enters column, 0.4 m tall, in units of the ray's length; 0 when it misses.
static float columnHit(const cv::Point3f & origin, const cv::Point3f & ray, const Column & column)
{
	const cv::Point2f d(ray.x, ray.y);
	const cv::Point2f o(origin.x - column.center.x, origin.y - column.center.y);
	const float a = d.dot(d);
	const float b = 2.0f * d.dot(o);
	const float disc = b*b - 4.0f*a*(o.dot(o) - column.radius*column.radius);
	if(disc < 0.0f)
	{
		return 0.0f;
	}
	const float t = (-b - std::sqrt(disc)) / (2.0f*a);
	const float z = origin.z + t*ray.z;
	return t > 0.0f && z >= 0.0f && z <= 0.4f ? t : 0.0f;
}

// The depth and the ground mask's label (0 floor, 1 obstacle) of what ray from origin meets first.
static std::pair<float, unsigned char> firstHit(const cv::Point3f & origin, const cv::Point3f & ray, const std::vector<Column> & columns)
{
	std::pair<float, unsigned char> hit(ray.z < 0.0f ? -origin.z / ray.z : 0.0f, 0);
	for(const Column & column : columns)
	{
		const float t = columnHit(origin, ray, column);
		if(t > 0.0f && (hit.first == 0.0f || t < hit.first))
		{
			hit = std::make_pair(t, 1);
		}
	}
	return hit;
}

// What a camera 0.3 m up at origin, looking along yaw over flat floor with columns standing on
// it, sees: the camera's model, depth and ground mask.
static void cameraOverFloor(const cv::Point3f & origin, float yaw, const std::vector<Column> & columns, CameraModel & model, cv::Mat & depth, cv::Mat & labels)
{
	model = CameraModel(100.0, 100.0, 159.5, 119.5,
			Transform(origin.x, origin.y, origin.z, 0, 0, yaw) * CameraModel::opticalRotation(), 0.0, cv::Size(320, 240));
	depth = cv::Mat(240, 320, CV_32FC1);
	labels = cv::Mat(240, 320, CV_8UC1);
	for(int v=0; v<depth.rows; ++v)
	{
		for(int u=0; u<depth.cols; ++u)
		{
			const float x = 1.0f;
			const float y = -(u-159.5f)/100.0f;
			const cv::Point3f ray(x*std::cos(yaw) - y*std::sin(yaw), x*std::sin(yaw) + y*std::cos(yaw), -(v-119.5f)/100.0f);
			const std::pair<float, unsigned char> hit = firstHit(origin, ray, columns);
			depth.at<float>(v, u) = hit.first;
			labels.at<unsigned char>(v, u) = hit.second;
		}
	}
}

// A camera 0.12 m behind the robot's origin, looking along x.
static SensorData floorWithColumns(const std::vector<Column> & columns)
{
	CameraModel model;
	cv::Mat depth, labels;
	cameraOverFloor(cv::Point3f(-0.12f, 0.0f, 0.3f), 0.0f, columns, model, depth, labels);
	SensorData data(cv::Mat(240, 320, CV_8UC3, cv::Scalar::all(0)), depth, model);
	data.setLabels(labels);
	return data;
}

// The rena robot's two cameras: one 0.12 m ahead of its origin looking forward, one 0.36 m
// behind it looking back.
static SensorData floorWithColumnsFromBothEnds(const std::vector<Column> & columns)
{
	std::vector<CameraModel> models(2);
	cv::Mat depth[2], labels[2];
	cameraOverFloor(cv::Point3f(0.12f, 0.0f, 0.3f), 0.0f, columns, models[0], depth[0], labels[0]);
	cameraOverFloor(cv::Point3f(-0.36f, 0.0f, 0.3f), float(M_PI), columns, models[1], depth[1], labels[1]);
	cv::Mat bothDepths, bothLabels;
	cv::hconcat(depth[0], depth[1], bothDepths);
	cv::hconcat(labels[0], labels[1], bothLabels);
	SensorData data(cv::Mat(240, 640, CV_8UC3, cv::Scalar::all(0)), bothDepths, models);
	data.setLabels(bothLabels);
	return data;
}

// The rena robot's grid parameters.
static ParametersMap parkedRobotParams()
{
	ParametersMap params;
	params.insert(ParametersPair(Parameters::kGridCellSize(), "0.025"));
	params.insert(ParametersPair(Parameters::kGridRangeMax(), "1.0"));
	params.insert(ParametersPair(Parameters::kGridRayTracing(), "true"));
	params.insert(ParametersPair(Parameters::kGrid3D(), "false"));
	params.insert(ParametersPair(Parameters::kGridSemanticSegmentation(), "true"));
	params.insert(ParametersPair(Parameters::kGridMaxObstacleHeight(), "0.5"));
	params.insert(ParametersPair(Parameters::kGridGlobalProbClampingMax(), "0.8"));
	return params;
}

static void addLocalGrid(LocalGridMaker & maker, LocalGridCache & cache, int id, const SensorData & data, const Transform & pose)
{
	Signature node(data);
	node.setPose(pose);
	cv::Mat ground, obstacles, empty;
	cv::Point3f viewPoint;
	maker.createLocalMap(node, ground, obstacles, empty, viewPoint);
	cache.add(id, ground, obstacles, empty, maker.getCellSize(), viewPoint);
}

// The live frame into the map as rtabmap_ros's map_always_update puts it: node 0.
static void updateLive(LocalGridMaker & maker, LocalGridCache & cache, OccupancyGrid & map, const SensorData & data, const Transform & pose)
{
	addLocalGrid(maker, cache, 0, data, pose);
	std::map<int, Transform> poses;
	poses.insert(std::make_pair(0, pose));
	map.update(poses);
}

static int occupiedCells(const OccupancyGrid & map)
{
	float xMin, yMin;
	const cv::Mat grid = map.getMap(xMin, yMin);
	return cv::countNonZero(grid == 100);
}

static int occupiedCellsAround(const OccupancyGrid & map, const cv::Point3f & center, float radius)
{
	float xMin, yMin;
	const cv::Mat grid = map.getMap(xMin, yMin);
	const float cellSize = map.getCellSize();
	int occupied = 0;
	for(int y=0; y<grid.rows; ++y)
	{
		for(int x=0; x<grid.cols; ++x)
		{
			const float d = std::hypot(xMin + (x+0.5f)*cellSize - center.x, yMin + (y+0.5f)*cellSize - center.y);
			occupied += d <= radius && grid.at<signed char>(y, x) == 100 ? 1 : 0;
		}
	}
	return occupied;
}

} // namespace

// At a yaw off the map's axes every map cell the live frame sees gets a vote.
TEST(LocalGridMakerTest, LiveFrameVotesEveryCellItSees)
{
	LocalGridMaker maker(parkedRobotParams());
	LocalGridCache cache;
	OccupancyGrid map(&cache, parkedRobotParams());
	const Transform pose(0.31f, -0.17f, 0.0f, 0.0f, 0.0f, 1.02f);
	updateLive(maker, cache, map, floorWithColumns({}), pose);

	float xMin, yMin;
	const cv::Mat grid = map.getMap(xMin, yMin);
	const Transform toRobot = pose.inverse();
	int seen = 0;
	int unvoted = 0;
	for(int y=0; y<grid.rows; ++y)
	{
		for(int x=0; x<grid.cols; ++x)
		{
			const cv::Point3f p = util3d::transformPoint(cv::Point3f(xMin + (x+0.5f)*0.025f, yMin + (y+0.5f)*0.025f, 0.0f), toRobot);
			const cv::Point2f fromCamera(p.x + 0.12f, p.y);
			// within the range, the field of view, and past the floor hidden below the camera
			if(cv::norm(fromCamera) > 0.95 || fromCamera.x < 0.35f || std::fabs(fromCamera.y) > 1.4f*fromCamera.x)
			{
				continue;
			}
			++seen;
			unvoted += grid.at<signed char>(y, x) == -1 ? 1 : 0;
		}
	}
	EXPECT_GT(seen, 500);
	EXPECT_EQ(unvoted, 0) << "of " << seen << " cells seen";
}

// People who stood by the parked robot and left: each cell they marked clears with one miss per
// update, the four that take it from the clamp at 0.8 under 0.5.
TEST(LocalGridMakerTest, MarksAroundAParkedRobotClear)
{
	LocalGridMaker maker(parkedRobotParams());
	LocalGridCache cache;
	OccupancyGrid map(&cache, parkedRobotParams());
	const Transform pose(0.31f, -0.17f, 0.0f, 0.0f, 0.0f, 1.02f);
	const std::vector<Column> people = {
			{cv::Point2f(0.735f, -0.735f), 0.05f},  // 0.99 m ahead-right of the robot's origin
			{cv::Point2f(0.638f, 0.636f), 0.05f}};  // 0.94 m ahead-left of the camera
	for(int i=0; i<8; ++i)
	{
		updateLive(maker, cache, map, floorWithColumns(people), pose);
	}
	const int marked = occupiedCells(map);
	ASSERT_GT(marked, 0);

	for(int i=0; i<3; ++i)
	{
		updateLive(maker, cache, map, floorWithColumns({}), pose);
	}
	EXPECT_EQ(occupiedCells(map), marked) << "more than one miss per update";
	updateLive(maker, cache, map, floorWithColumns({}), pose);
	EXPECT_EQ(occupiedCells(map), 0);
}

// A person who stood in front of a robot with a camera at each end, just inside the range from
// its origin, is marked though far from the mean of the cameras, and clears once gone.
TEST(LocalGridMakerTest, MarksToTheRangeOfARobotWithTwoCamerasClear)
{
	LocalGridMaker maker(parkedRobotParams());
	LocalGridCache cache;
	OccupancyGrid map(&cache, parkedRobotParams());
	const Transform pose(0.31f, -0.17f, 0.0f, 0.0f, 0.0f, 1.02f);
	const Column person = {cv::Point2f(0.93f, 0.1f), 0.03f};
	const cv::Point3f personAt = util3d::transformPoint(cv::Point3f(person.center.x, person.center.y, 0.0f), pose);
	for(int i=0; i<8; ++i)
	{
		updateLive(maker, cache, map, floorWithColumnsFromBothEnds({person}), pose);
	}
	ASSERT_GT(occupiedCellsAround(map, personAt, 0.1f), 0);

	for(int i=0; i<4; ++i)
	{
		updateLive(maker, cache, map, floorWithColumnsFromBothEnds({}), pose);
	}
	EXPECT_EQ(occupiedCellsAround(map, personAt, 0.1f), 0);
}

// A wall marked from up close keeps its marks once the robot backs off and sees it just past the
// range from its origin, where it no longer marks it.
TEST(LocalGridMakerTest, MarksPastTheRangeKeepTheirCells)
{
	LocalGridMaker maker(parkedRobotParams());
	LocalGridCache cache;
	OccupancyGrid map(&cache, parkedRobotParams());
	const Transform close(0.31f, -0.17f, 0.0f, 0.0f, 0.0f, 1.02f);
	const Transform backedOff = close * Transform(-0.27f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f);
	const Column wall = {cv::Point2f(0.8f, 0.0f), 0.05f};
	const cv::Point3f wallAt = util3d::transformPoint(cv::Point3f(wall.center.x, wall.center.y, 0.0f), close);
	for(int i=0; i<4; ++i)
	{
		updateLive(maker, cache, map, floorWithColumnsFromBothEnds({wall}), close);
	}
	const int marked = occupiedCellsAround(map, wallAt, 0.1f);
	ASSERT_GT(marked, 0);

	for(int i=0; i<8; ++i)
	{
		updateLive(maker, cache, map, floorWithColumnsFromBothEnds({Column{cv::Point2f(1.07f, 0.0f), 0.05f}}), backedOff);
	}
	EXPECT_EQ(occupiedCellsAround(map, wallAt, 0.1f), marked);
}

// Nodes stored while a person stood by the parked robot keep the person; a full update (a loop
// closure moving every node past GridGlobal/UpdateError) assembles them again, but the cells the
// live frame cleared since stay clear, and a wall still there stays marked.
TEST(LocalGridMakerTest, ClearedMarksStayClearThroughAFullUpdate)
{
	LocalGridMaker maker(parkedRobotParams());
	LocalGridCache cache;
	OccupancyGrid map(&cache, parkedRobotParams());
	const Transform pose(0.31f, -0.17f, 0.0f, 0.0f, 0.0f, 1.02f);
	const Column wall = {cv::Point2f(0.5f, -0.4f), 0.05f};
	const Column person = {cv::Point2f(0.6f, 0.3f), 0.05f};
	std::map<int, Transform> poses;
	for(int id=1; id<=4; ++id)
	{
		addLocalGrid(maker, cache, id, floorWithColumns({wall, person}), pose);
		poses.insert(std::make_pair(id, pose));
	}
	poses.insert(std::make_pair(0, pose));
	for(int i=0; i<4; ++i)
	{
		addLocalGrid(maker, cache, 0, floorWithColumns({wall, person}), pose);
		map.update(poses);
	}
	const cv::Point3f personAt = util3d::transformPoint(cv::Point3f(person.center.x, person.center.y, 0.0f), pose);
	const cv::Point3f wallAt = util3d::transformPoint(cv::Point3f(wall.center.x, wall.center.y, 0.0f), pose);
	ASSERT_GT(occupiedCellsAround(map, personAt, 0.1f), 0);
	for(int i=0; i<6; ++i)
	{
		addLocalGrid(maker, cache, 0, floorWithColumns({wall}), pose);
		map.update(poses);
	}
	ASSERT_EQ(occupiedCellsAround(map, personAt, 0.1f), 0);

	const Transform correction(0.02f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f);
	for(std::map<int, Transform>::iterator iter=poses.begin(); iter!=poses.end(); ++iter)
	{
		iter->second = correction * pose;
	}
	ASSERT_TRUE(map.fullUpdateNeeded(poses));
	addLocalGrid(maker, cache, 0, floorWithColumns({wall}), correction * pose);
	map.update(poses);
	EXPECT_EQ(occupiedCellsAround(map, util3d::transformPoint(personAt, correction), 0.1f), 0);
	EXPECT_GT(occupiedCellsAround(map, util3d::transformPoint(wallAt, correction), 0.1f), 0);
}

// The live view kept through a full update reaches past the stored nodes' cells: a box only the
// live frame saw, behind a robot whose nodes look ahead only, stays marked.
TEST(LocalGridMakerTest, LiveMarksPastTheNodesStayThroughAFullUpdate)
{
	LocalGridMaker maker(parkedRobotParams());
	LocalGridCache cache;
	OccupancyGrid map(&cache, parkedRobotParams());
	const Transform pose(0.31f, -0.17f, 0.0f, 0.0f, 0.0f, 1.02f);
	const Column box = {cv::Point2f(-0.75f, 0.0f), 0.05f};
	std::map<int, Transform> poses;
	for(int id=1; id<=4; ++id)
	{
		addLocalGrid(maker, cache, id, floorWithColumns({}), pose);
		poses.insert(std::make_pair(id, pose));
	}
	poses.insert(std::make_pair(0, pose));
	for(int i=0; i<4; ++i)
	{
		addLocalGrid(maker, cache, 0, floorWithColumnsFromBothEnds({box}), pose);
		map.update(poses);
	}
	addLocalGrid(maker, cache, 0, floorWithColumns({}), pose);
	map.update(poses);
	const cv::Point3f boxAt = util3d::transformPoint(cv::Point3f(box.center.x, box.center.y, 0.0f), pose);
	ASSERT_GT(occupiedCellsAround(map, boxAt, 0.1f), 0);

	const Transform correction(0.02f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f);
	for(std::map<int, Transform>::iterator iter=poses.begin(); iter!=poses.end(); ++iter)
	{
		iter->second = correction * pose;
	}
	ASSERT_TRUE(map.fullUpdateNeeded(poses));
	addLocalGrid(maker, cache, 0, floorWithColumns({}), correction * pose);
	map.update(poses);
	EXPECT_GT(occupiedCellsAround(map, util3d::transformPoint(boxAt, correction), 0.1f), 0);
}

// A cell the live frame cleared stays clear through a full update when it lies at the edge of the
// live reach, past where the reach's bounds round down to.
TEST(LocalGridMakerTest, ClearedMarksAtTheEdgeOfTheLiveReachStayClear)
{
	LocalGridCache cache;
	OccupancyGrid map(&cache, parkedRobotParams());
	const float cellSize = map.getCellSize();
	const cv::Vec2f mark(0.5075f, 0.0f);
	cv::Mat nodeEmpty(1, 2, CV_32FC2);
	nodeEmpty.at<cv::Vec2f>(0, 0) = cv::Vec2f(-0.9925f, 0.0f);
	nodeEmpty.at<cv::Vec2f>(0, 1) = cv::Vec2f(-0.9925f, 0.3f);
	cache.add(1, cv::Mat(), cv::Mat(1, 1, CV_32FC2, mark), nodeEmpty, cellSize);
	std::map<int, Transform> poses;
	poses.insert(std::make_pair(1, Transform::getIdentity()));
	poses.insert(std::make_pair(0, Transform::getIdentity()));
	for(int i=0; i<4; ++i)
	{
		cache.add(0, cv::Mat(), cv::Mat(), cv::Mat(1, 1, CV_32FC2, mark), cellSize);
		map.update(poses);
	}
	ASSERT_EQ(occupiedCellsAround(map, cv::Point3f(mark[0], mark[1], 0.0f), 0.01f), 0);

	const Transform correction(0.05f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f);
	for(std::map<int, Transform>::iterator iter=poses.begin(); iter!=poses.end(); ++iter)
	{
		iter->second = correction;
	}
	ASSERT_TRUE(map.fullUpdateNeeded(poses));
	cache.add(0, cv::Mat(), cv::Mat(), cv::Mat(1, 1, CV_32FC2, cv::Vec2f(-0.51f, 0.0f)), cellSize);
	map.update(poses);
	EXPECT_EQ(occupiedCellsAround(map, cv::Point3f(mark[0]+0.05f, mark[1], 0.0f), 0.01f), 0);
}

// A full update on a new keyframe comes with no live frame (rtabmap_ros sends the live frame only
// when it stored no node): the new node stands for it and the marks it cleared stay clear.
TEST(LocalGridMakerTest, ClearedMarksStayClearThroughAFullUpdateOnAKeyframe)
{
	LocalGridMaker maker(parkedRobotParams());
	LocalGridCache cache;
	OccupancyGrid map(&cache, parkedRobotParams());
	const Transform pose(0.31f, -0.17f, 0.0f, 0.0f, 0.0f, 1.02f);
	const Column wall = {cv::Point2f(0.5f, -0.4f), 0.05f};
	const Column person = {cv::Point2f(0.6f, 0.3f), 0.05f};
	std::map<int, Transform> poses;
	for(int id=1; id<=4; ++id)
	{
		addLocalGrid(maker, cache, id, floorWithColumns({wall, person}), pose);
		poses.insert(std::make_pair(id, pose));
	}
	poses.insert(std::make_pair(0, pose));
	for(int i=0; i<10; ++i)
	{
		addLocalGrid(maker, cache, 0, floorWithColumns({wall}), pose);
		map.update(poses);
	}
	const cv::Point3f personAt = util3d::transformPoint(cv::Point3f(person.center.x, person.center.y, 0.0f), pose);
	ASSERT_EQ(occupiedCellsAround(map, personAt, 0.1f), 0);

	const Transform correction(0.02f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f);
	poses.erase(0);
	for(std::map<int, Transform>::iterator iter=poses.begin(); iter!=poses.end(); ++iter)
	{
		iter->second = correction * pose;
	}
	addLocalGrid(maker, cache, 5, floorWithColumns({wall}), correction * pose);
	poses.insert(std::make_pair(5, correction * pose));
	ASSERT_TRUE(map.fullUpdateNeeded(poses));
	map.update(poses);
	EXPECT_EQ(occupiedCellsAround(map, util3d::transformPoint(personAt, correction), 0.1f), 0);
}

// The node nearest the live frame can leave the graph in the update that rebuilds the map: the
// live view is moved as the nearest node that stays.
TEST(LocalGridMakerTest, ClearedMarksStayClearWhenTheNearestNodeLeaves)
{
	LocalGridMaker maker(parkedRobotParams());
	LocalGridCache cache;
	OccupancyGrid map(&cache, parkedRobotParams());
	const Transform pose(0.31f, -0.17f, 0.0f, 0.0f, 0.0f, 1.02f);
	const Column wall = {cv::Point2f(0.5f, -0.4f), 0.05f};
	const Column person = {cv::Point2f(0.6f, 0.3f), 0.05f};
	std::map<int, Transform> poses;
	for(int id=1; id<=4; ++id)
	{
		const Transform nodePose = Transform(0.0f, 0.01f*float(id-1), 0.0f, 0.0f, 0.0f, 0.0f) * pose;
		addLocalGrid(maker, cache, id, floorWithColumns({wall, person}), nodePose);
		poses.insert(std::make_pair(id, nodePose));
	}
	poses.insert(std::make_pair(0, pose));
	for(int i=0; i<10; ++i)
	{
		addLocalGrid(maker, cache, 0, floorWithColumns({wall}), pose);
		map.update(poses);
	}
	const cv::Point3f personAt = util3d::transformPoint(cv::Point3f(person.center.x, person.center.y, 0.0f), pose);
	ASSERT_EQ(occupiedCellsAround(map, personAt, 0.1f), 0);

	const Transform correction(0.02f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f);
	poses.erase(1);
	for(std::map<int, Transform>::iterator iter=poses.begin(); iter!=poses.end(); ++iter)
	{
		iter->second = correction * iter->second;
	}
	ASSERT_TRUE(map.fullUpdateNeeded(poses));
	addLocalGrid(maker, cache, 0, floorWithColumns({wall}), correction * pose);
	map.update(poses);
	EXPECT_EQ(occupiedCellsAround(map, util3d::transformPoint(personAt, correction), 0.1f), 0);
}
